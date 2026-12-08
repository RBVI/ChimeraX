#include "flying_edges_inst.h"

template void flying_edges_surface<unsigned short int>(const Reference_Counted_Array::Array<unsigned short int> &, float, bool, Contour_Surface **);
template void flying_edges_surface<int>(const Reference_Counted_Array::Array<int> &, float, bool, Contour_Surface **);
