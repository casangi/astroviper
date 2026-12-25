// The beam models of the reference (antenna_beams/beam_model_cpp) as a unit of this module, with
// the check of the floating-point options that every unit of a fast module has. The check comes
// last because it includes <cfloat>: after that, <cmath> does not define NAN on macOS.

#include "../../../../processing_functions/antenna_beams/beam_model_cpp/src/beam_model.cpp"

#include "strict_fp.hpp"
