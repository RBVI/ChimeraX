#include "flying_edges_inst.h"

template void flying_edges_surface<unsigned char>(const Reference_Counted_Array::Array<unsigned char> &, float, bool, Contour_Surface **);
template void flying_edges_surface<short int>(const Reference_Counted_Array::Array<short int> &, float, bool, Contour_Surface **);
