#include "flying_edges_inst.h"

template void flying_edges_surface<unsigned int>(const Reference_Counted_Array::Array<unsigned int> &, float, bool, Contour_Surface **);
template void flying_edges_surface<long int>(const Reference_Counted_Array::Array<long int> &, float, bool, Contour_Surface **);
