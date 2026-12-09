#include "flying_edges_inst.h"

template void flying_edges_surface<unsigned long int>(const Reference_Counted_Array::Array<unsigned long int> &, float, bool, Contour_Surface **);
template void flying_edges_surface<float>(const Reference_Counted_Array::Array<float> &, float, bool, Contour_Surface **);
