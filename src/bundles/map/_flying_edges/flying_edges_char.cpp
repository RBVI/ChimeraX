#include "flying_edges_inst.h"

template void flying_edges_surface<char>(const Reference_Counted_Array::Array<char> &, float, bool, Contour_Surface **);
template void flying_edges_surface<signed char>(const Reference_Counted_Array::Array<signed char> &, float, bool, Contour_Surface **);
