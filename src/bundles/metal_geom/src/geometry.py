# --- UCSF Chimera Copyright ---
# Copyright (c) 2000-2009 Regents of the University of California.
# All rights reserved.  This software provided pursuant to a
# license agreement containing restrictions on its disclosure,
# duplication and use.  This notice must be embedded in or
# attached to all copies, including partial copies, of the
# software or any revisions or derivations thereof.
# --- UCSF Chimera Copyright ---
#
# $Id: copyright 26655 2009-01-07 22:02:30Z gregc $

from .geom_data import min_angles, norm_vecs

class Geometry:
	def __init__(self, desc):
		self.description = desc

	def __str__(self):
		return self.description

	def __getattr__(self, attr_name):
		if attr_name == "min_angle":
			return min_angles[self.description]
		if attr_name == "norm_vecs":
			return norm_vecs[self.description]
		if attr_name == "coordination_number":
			return len(self.norm_vecs)
		raise AttributeError("No attribute named '%s'" % attr_name)

	def angle_sep_ok(self, lig_loc, min_sep, dists):
		try:
			aso_cache = self.aso_cache
		except AttributeError:
			aso_cache = self.aso_cache = {}
		key = tuple([lig_loc, min_sep] + dists)
		if key not in aso_cache:
			if lig_loc == "min":
				targetD = min(dists)
			elif lig_loc == "max":
				targetD = max(dists)
			else:
				targetD = sum(dists) / len(dists)
			from math import sin, radians
			aso_cache[key] = min_sep < targetD * 2.0 * sin(radians(self.min_angle/2.0))
		return aso_cache[key]
