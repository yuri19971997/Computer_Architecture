#include "bp_api.h"
#include <vector>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

// Branch predictor states encoded as enums for readability.
// These represent the 2-bit saturating counter states.
// FSM transitions are made based on whether the actual branch was taken or not.
enum PredictorState {
	STRONGLY_NOT_TAKEN = 0, // Confident the branch will not be taken
	WEAKLY_NOT_TAKEN = 1,   // Slightly biased against taking the branch
	WEAKLY_TAKEN = 2,       // Slightly biased in favor of taking the branch
	STRONGLY_TAKEN = 3      // Confident the branch will be taken
};

// A structure for a BTB entry. Each entry can store one branch's metadata.
// Used to hold information for prediction and updating based on PC tag matching.
struct BTBEntry {
	bool isValid;              // Whether the entry is valid or not (used to detect uninitialized rows)
	uint32_t tag;             // Tag extracted from PC for collision avoidance between branches with same index
	uint32_t target;          // Target PC of the branch instruction if taken
	uint32_t localHistory;    // Local history register (used only if local history is enabled)
	PredictorState* fsmTable; // Local FSM table (only used when local FSMs are enabled)

	// Constructor initializes fields to default values (invalid entry)
	BTBEntry() {
		isValid = false;
		tag = 0;
		target = 0;
		localHistory = 0;
		fsmTable = NULL;
	}
};

// Central data structure for the predictor simulator
// Holds all configuration parameters, history, FSM tables, and statistical counters
class BranchPredictorCore {
public:
	// Predictor configuration parameters (input from init)
	unsigned btbSize;              // Number of entries in the BTB
	unsigned historyBits;         // Number of bits used for branch history
	unsigned tagBits;             // Number of bits used for tag identification
	unsigned initialFSMState;     // Initial state of the FSMs (typically 1 or 2)
	bool globalHistoryEnabled;    // Whether to use global history register or per-entry history
	bool globalFSMEnabled;        // Whether to use global FSM table or per-entry FSM tables
	int shareMode;                // Determines type of sharing (0=no share, 1=LSB share, 2=MID share)

	// Internal storage structures
	std::vector<BTBEntry> btbEntries;  // BTB entries array
	uint32_t globalHistoryRegister;   // Global history register (used if globalHistoryEnabled)
	PredictorState* globalFSMTable;   // Global FSM table (used if globalFSMEnabled)

	// Bit mask used for history size limitation (e.g., 0b1111 for 4-bit history)
	uint32_t historyMask;

	// Statistics counters for performance tracking
	unsigned totalBranches;       // Total number of branch instructions processed
	unsigned totalFlushes;        // Number of mispredictions (flushes)
	unsigned totalMemoryBits;     // Total memory consumed by all prediction structures

	// Constructor initializes base values
	// Values will later be set in the BP_init API function
	BranchPredictorCore() {
		btbSize = 0;
		historyBits = 0;
		tagBits = 0;
		initialFSMState = 0;
		globalHistoryEnabled = false;
		globalFSMEnabled = false;
		shareMode = 0;

		globalHistoryRegister = 0;
		globalFSMTable = NULL;

		historyMask = 0;
		totalBranches = 0;
		totalFlushes = 0;
		totalMemoryBits = 0;
	}

	/**
	 * Converts a PC to an index into the BTB using modulo
	 * The PC is first right-shifted by 2 bits (alignment)
	 * This ensures all PC addresses map evenly and avoid alignment bits (always 00)
	 */
	unsigned extractBTBIndex(uint32_t pc) {
		return (pc >> 2) % btbSize;
	}

	/**
	 * Extracts the tag portion from the PC
	 * This uses the bits after BTB index bits and reduces them to tagBits size
	 * This tag helps distinguish between branches mapping to same BTB index
	 */
	uint32_t extractTag(uint32_t pc) {
		unsigned indexBits = (unsigned)std::log2(btbSize); // log2(btbSize) gives number of index bits used
		return (pc >> (2 + indexBits)) & ((1u << tagBits) - 1); // mask to obtain only tagBits bits
	}

	/**
	 * Determines which history register to use: global or local
	 * This supports both modes based on configuration
	 * index refers to BTB row index for local history lookup
	 */
	uint32_t getHistoryValue(unsigned index) {
		if (globalHistoryEnabled) {
			return globalHistoryRegister;
		} else {
			return btbEntries[index].localHistory;
		}
	}

	/**
	 * Applies the share mechanism to the PC if required
	 * There are three share modes: none (0), LSB-based (1), MID-based (2)
	 * This extracts a portion of the PC to mix with the history (via XOR) for indexing FSM
	 */
	uint32_t getShareBits(uint32_t pc) {
		uint32_t modValue = (1u << historyBits); // Ensures result is in FSM table size
		if (shareMode == 1) {
			return (pc >> 2) % modValue; // using LSB bits (removing alignment bits)
		} else if (shareMode == 2) {
			return (pc >> 16) % modValue; // using middle bits of PC (more dispersed entropy)
		}
		return 0; // no sharing applied
	}

	/**
	 * Determines which FSM table and which index inside it to use
	 * This depends on global/local FSM configuration and share mode
	 * Returns a pointer to the selected FSM counter
	 */
	PredictorState* resolveFSM(uint32_t pc, unsigned index) {
		uint32_t historyVal = getHistoryValue(index); // get current history pattern (global or local)
		uint32_t xorIndex = historyVal ^ getShareBits(pc); // optional XOR to diversify FSM usage
		if (globalFSMEnabled) {
			return &globalFSMTable[xorIndex]; // return address of global FSM
		} else {
			return &btbEntries[index].fsmTable[historyVal]; // return address of local FSM
		}
	}

	/**
	 * Shifts in the new 'taken' result into the history register
	 * Ensures masking to retain only 'historyBits' bits (removes MSBs if overflowed)
	 * Used in both global and local history modes
	 */
	void updateHistoryRegister(unsigned index, bool taken) {
		if (globalHistoryEnabled) {
			globalHistoryRegister = ((globalHistoryRegister << 1) | (taken ? 1 : 0)) & historyMask;
		} else {
			btbEntries[index].localHistory = ((btbEntries[index].localHistory << 1) | (taken ? 1 : 0)) & historyMask;
		}
	}

	/**
	 * Allocates and initializes a local FSM table for a specific BTB entry
	 * Used only if predictor uses local FSM tables
	 * Initializes all FSM states to initialFSMState (e.g., weakly not taken)
	 */
	void initLocalFSM(unsigned index) {
		if (btbEntries[index].fsmTable != NULL) {
			delete[] btbEntries[index].fsmTable; // free previously allocated FSM table if any
		}
		unsigned tableSize = (1u << historyBits); // total number of FSMs based on history patterns
		btbEntries[index].fsmTable = new PredictorState[tableSize]; // allocate new FSM table
		for (unsigned i = 0; i < tableSize; ++i) {
			btbEntries[index].fsmTable[i] = (PredictorState)initialFSMState; // initialize each FSM
		}
	}

	/**
	 * Updates FSM state by 2-bit logic based on actual outcome (taken or not)
	 * FSM counters saturate at 0 (strong not taken) and 3 (strong taken)
	 * Used to reinforce or weaken predictions over time
	 */
	void updateFSM(PredictorState* fsm, bool taken) {
		if (taken && *fsm < STRONGLY_TAKEN) {
			*fsm = (PredictorState)(*fsm + 1);
		} else if (!taken && *fsm > STRONGLY_NOT_TAKEN) {
			*fsm = (PredictorState)(*fsm - 1);
		}
	}

	/**
	 * Returns the current prediction according to FSM value
	 * FSM states 2 (weakly taken) and 3 (strongly taken) result in prediction 'taken'
	 * FSM states 0 and 1 result in prediction 'not taken'
	 */
	bool predictFromFSM(PredictorState fsm) {
		return fsm >= WEAKLY_TAKEN;
	}
};

// End of initial class declaration and helpers (before public API functions)

BranchPredictorCore* predictor = NULL;

/**
* Initializes the branch predictor with the specified parameters.
* This function is part of the external API and will be invoked by test scripts.
*
* @param btbSize         Number of entries in the BTB.
* @param historySize     Number of bits in history registers (global or local).
* @param tagSize         Number of bits used for identifying PC tags.
* @param fsmState        Initial FSM state (0 to 3).
* @param isGlobalHist    Whether the history register is global.
* @param isGlobalTable   Whether FSM table is global.
* @param Shared          Sharing mode: 0=no share, 1=LSB, 2=MID.
*
* @return 0 on success.
*/
int BP_init(unsigned btbSize, unsigned historySize, unsigned tagSize,
		   unsigned fsmState, bool isGlobalHist, bool isGlobalTable, int Shared) {

   // Allocate predictor object
   predictor = new BranchPredictorCore();

   // Store configuration parameters
   predictor->btbSize = btbSize;
   predictor->historyBits = historySize;
   predictor->tagBits = tagSize;
   predictor->initialFSMState = fsmState;
   predictor->globalHistoryEnabled = isGlobalHist;
   predictor->globalFSMEnabled = isGlobalTable;
   predictor->shareMode = Shared;

   // Initialize statistics
   predictor->totalBranches = 0;
   predictor->totalFlushes = 0;

   // Compute mask to retain only 'historySize' bits (e.g., 0b1111 if historySize = 4)
   predictor->historyMask = (1u << historySize) - 1;

   // Initialize BTB entries vector with default-constructed entries
   predictor->btbEntries = std::vector<BTBEntry>(btbSize);

   // Allocate and initialize FSM structures based on configuration
   if (isGlobalTable) {
	   // Global FSM: one shared table for all branches
	   unsigned fsmTableSize = (1u << historySize);
	   predictor->globalFSMTable = new PredictorState[fsmTableSize];
	   for (unsigned i = 0; i < fsmTableSize; ++i) {
		   predictor->globalFSMTable[i] = (PredictorState)fsmState;
	   }
   } else {
	   // Local FSM: each BTB entry gets its own FSM table (allocated later)
	   for (unsigned i = 0; i < btbSize; ++i) {
		   predictor->initLocalFSM(i); // allocate per-entry FSM
	   }
   }

   // Initialize memory size counter according to predictor layout
   unsigned btbRowBits = 1 + 30 + tagSize; // valid + target + tag
   if (!isGlobalHist) {
	   btbRowBits += historySize; // local history per row
   }
   if (!isGlobalTable) {
	   btbRowBits += (1u << historySize) * 2; // local FSM per row
   }
   predictor->totalMemoryBits = btbSize * btbRowBits;
   if (isGlobalHist) {
	   predictor->totalMemoryBits += historySize;
   }
   if (isGlobalTable) {
	   predictor->totalMemoryBits += (1u << historySize) * 2;
   }

   return 0; // Initialization successful
}

/**
* Predicts whether the branch at the given PC will be taken.
* Also returns the predicted target address (either branch target or PC+4).
*
* This function should not modify any internal state (read-only prediction).
*
* @param pc   Program counter of the branch instruction
* @param dst  Pointer to store the predicted target address
*
* @return true if branch is predicted taken, false otherwise
*/
bool BP_predict(uint32_t pc, uint32_t *dst) {
   predictor->totalBranches++; // Increment branch count

   unsigned index = predictor->extractBTBIndex(pc); // Index into BTB
   uint32_t tag = predictor->extractTag(pc);        // Extract tag for validation

   // Fetch the relevant BTB entry
   BTBEntry& entry = predictor->btbEntries[index];

   // Check if this entry is valid and matches the tag
   if (!entry.isValid || entry.tag != tag) {
	   *dst = pc + 4; // Default not-taken prediction
	   return false;  // Predict not taken
   }

   // Resolve which FSM state to use for this prediction
   PredictorState* fsm = predictor->resolveFSM(pc, index);

   // Use FSM to decide taken/not-taken
   bool prediction = predictor->predictFromFSM(*fsm);
   *dst = prediction ? entry.target : pc + 4;

   return prediction;
}

/**
* Updates the branch predictor based on the actual branch outcome.
* Should be called after each branch to adjust prediction model.
*
* @param pc        Program counter of the branch instruction
* @param targetPc  Actual target PC of the branch (only used if taken)
* @param taken     Actual outcome of the branch (true if taken)
* @param pred_dst  The predicted destination PC (used for flush tracking)
*/
void BP_update(uint32_t pc, uint32_t targetPc, bool taken, uint32_t pred_dst) {
   // Compute the index and tag to locate or create the BTB entry for this branch
   unsigned index = predictor->extractBTBIndex(pc);
   uint32_t tag = predictor->extractTag(pc);
   BTBEntry& entry = predictor->btbEntries[index];

   // Case 1: Entry does not exist or is invalid → initialize a new entry
   if (!entry.isValid || entry.tag != tag) {
	   // Mark entry as valid and store identifying data
	   entry.isValid = true;
	   entry.tag = tag;
	   entry.target = targetPc;           // Store actual branch target
	   entry.localHistory = 0;            // Reset local history for new branch

	   // Allocate local FSM table only if FSMs are local (per-entry)
	   if (!predictor->globalFSMEnabled) {
		   predictor->initLocalFSM(index); // Create fresh FSM for local context
	   }
   } else {
	   // Case 2: Existing and matching entry → update target if branch was taken
	   if (taken) {
		   entry.target = targetPc; // Refresh target info to maintain accuracy
	   }
   }

   // Obtain pointer to the FSM responsible for this prediction
   PredictorState* fsm = predictor->resolveFSM(pc, index);

   // Update FSM state based on the actual outcome (taken or not)
   predictor->updateFSM(fsm, taken);

   // Update branch history (global or per-entry based on mode)
   predictor->updateHistoryRegister(index, taken);

   // Determine the correct next PC and compare with predicted to track mispredictions
   uint32_t correctTarget = taken ? targetPc : pc + 4;
   if (correctTarget != pred_dst) {
	   predictor->totalFlushes++; // Count a flush when actual != predicted outcome
   }
}


/**
* Fills out the provided SIM_stats struct with current statistics of the predictor.
* This function provides access to the total number of branches, number of flushes,
* and total memory used by the predictor.
*
* @param curStats  Pointer to a SIM_stats struct to be filled.
*/
void BP_GetStats(SIM_stats *curStats) {
   // Copy current statistics from internal predictor state
   curStats->flush_num = predictor->totalFlushes;      // Total mispredictions (flushes)
   curStats->br_num = predictor->totalBranches;         // Total branches encountered
   curStats->size = predictor->totalMemoryBits;         // Total memory used (in bits)
}
