// Compute programs of the GPU encoder (cyntc_encode, an offline tool: always embedded, never loaded
// by the runtime). Same format as src/runtime/programs.inc.

CYNTC_PROGRAM(bc7_hints, "train/cyntc_bc7_hints.slang", "mainBc7Hints", "spirv_1_5", "", "")
CYNTC_PROGRAM(train_step, "train/cyntc_train_step.slang", "mainTrainStep", "spirv_1_5", "", "")
CYNTC_PROGRAM(train_step_atomicf32, "train/cyntc_train_step.slang", "mainTrainStep", "spirv_1_6", "spvAtomicFloat32AddEXT", "CYNTC_USE_HW_FLOAT_ATOMIC=1")
CYNTC_PROGRAM(train_optim_check, "train/cyntc_optim.slang", "mainOptimCheck", "spirv_1_5", "", "")
CYNTC_PROGRAM(train_optim_adam, "train/cyntc_optim.slang", "mainOptimAdam", "spirv_1_5", "", "")
CYNTC_PROGRAM(train_optim_finalize, "train/cyntc_optim.slang", "mainOptimFinalize", "spirv_1_5", "", "")
