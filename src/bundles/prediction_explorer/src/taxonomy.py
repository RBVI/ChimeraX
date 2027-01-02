# vim: set expandtab shiftwidth=4 softtabstop=4:

# === UCSF ChimeraX Copyright ===
# Copyright 2022 Regents of the University of California. All rights reserved.
# The ChimeraX application is provided pursuant to the ChimeraX license
# agreement, which covers academic and commercial uses. For more details, see
# <https://www.rbvi.ucsf.edu/chimerax/docs/licensing.html>
#
# This particular file is part of the ChimeraX library. You can also
# redistribute and/or modify it under the terms of the GNU Lesser General
# Public License version 2.1 as published by the Free Software Foundation.
# For more details, see
# <https://www.gnu.org/licenses/old-licenses/lgpl-2.1.html>
#
# THIS SOFTWARE IS PROVIDED "AS IS" WITHOUT WARRANTY OF ANY KIND, EITHER
# EXPRESSED OR IMPLIED, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES
# OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE. ADDITIONAL LIABILITY
# LIMITATIONS ARE DESCRIBED IN THE GNU LESSER GENERAL PUBLIC LICENSE
# VERSION 2.1
#
# This notice must be embedded in or attached to all copies, including partial
# copies, of the software or any revisions or derivations thereof.
# === UCSF ChimeraX Copyright ===

from os.path import join, dirname
TAXONOMY_DATA_DIR = join(dirname(__file__), 'taxonomy_data')

class UniprotToTaxonomyMap:
    def __init__(self, npz_path):
        from numpy import load
        taxids = load(npz_path)
        self._uid_hashes = taxids['uid_hashes']
        self._tax_ids = taxids['tax_ids']

    def find(self, uniprot_id):
        h = self._hash_uniprot_id(uniprot_id)
        # searchsorted becomes 100,000 times slower if hash is not cast to uint64 and key is not in array.
        from numpy import uint64
        h = uint64(h)
        hashes = self._uid_hashes
        from numpy import searchsorted
        i = searchsorted(hashes, h)
        if i < len(hashes) and hashes[i] == h:
            return self._tax_ids[i]
        return None

    def _hash_uniprot_id(self, uniprot_id):
        from hashlib import sha1
        return int(sha1(uniprot_id.encode("utf-8")).hexdigest()[:16], 16)

def uniprot_ids_to_taxonomy_ids(uniprot_ids):
    tax_id_map = _taxonomy_map()
    return [tax_id_map.find(uid) for uid in uniprot_ids]

_tax_id_map = None
def _taxonomy_map(taxonomy_map_path = join(TAXONOMY_DATA_DIR, 'mmseqs_tax_ids.npz')):
    global _tax_id_map
    if _tax_id_map is None:
        from os.path import join
        _tax_id_map = UniprotToTaxonomyMap(tax_map_path)
    return _tax_id_map

def uniprot_ids_to_taxonomy_tree(uniprot_ids):
    tax_id_map = _taxonomy_map()
    tax_ids = [tax_id_map.find(uid) for uid in uniprot_ids]
    nodes = {}
    for tax_id,uid in zip(tax_ids, uniprot_ids):
        if tax_id is None or not _known_taxonomy_id(tax_id):
            continue
        if tax_id in nodes:
            nodes[tax_id].add_uniprot_id(uid)
        else:
            lineage = _lineage(tax_id)
            prev_node = None
            for tid in lineage:
                node = nodes.get(tid)
                if node is None:
                    node = SequenceTaxonomyNode(tid)
                if tid == tax_id:
                    node.add_uniprot_id(uid)
                elif prev_node:
                    node.add_child_node(prev_node)
                if tid in nodes:
                    break
                else:
                    nodes[tid] = node
                    prev_node = node

    root_nodes = [node for node in nodes.values() if node.parent is None]
    if len(root_nodes) > 1:
        root_names = ', '.join(f'{n._taxonomy_id} {n._taxonomy_name}' for n in root_nodes)
        raise ValueError(f'Got {len(root_nodes)} root nodes: {root_names}')
    root_node = root_nodes[0]
    root_node.set_uniprot_counts()

    return root_node

class SequenceTaxonomyNode:
    def __init__(self, tax_id):
        self._taxonomy_id = tax_id
        self._taxonomy_name = _taxonomy_id_to_name(tax_id)
        self._taxonomy_common_name = _taxonomy_id_to_common_name(tax_id)
        self._taxonomy_rank = _taxonomy_id_to_rank(tax_id)
        self._uniprot_ids = []
        self._children = []
        self._parent = None
        self._uniprot_count = None
    def add_uniprot_id(self, uniprot_id):
        self._uniprot_ids.append(uniprot_id)
    def add_child_node(self, node):
        self._children.append(node)
        node._parent = self
    @property
    def parent(self):
        return self._parent
    def all_nodes(self):
        nodes = [self]
        for c in self._children:
            nodes.extend(c.all_nodes())
        return nodes
    def set_uniprot_counts(self):
        count = sum([c.set_uniprot_counts() for c in self._children], 0) + len(self._uniprot_ids)
        self._uniprot_count = count
        return count
    @property
    def count(self):
        return self._uniprot_count
    def taxonomy_tree_listing(self, count_threshold = 0, indent_level = 0, show_unbranched = True):
        lines = []
        count = self.count
        if count >= count_threshold:
            show_node = True
            if not show_unbranched:
                children = [c for c in self._children if c.count >= count_threshold]
                if len(children) == 1:
                    show_node = False
            if show_node:
                indent = '.'*indent_level
                name = self._taxonomy_name
                if self._taxonomy_common_name:
                    name += f' ({self._taxonomy_common_name})'
                nu = len(self._uniprot_ids)
                if nu > 0:
                    cnt = f'+{count}, {nu}' if self._children else f'{nu}'
                else:
                    cnt = f'+{count}'
                if hasattr(self, 'mean_percent_identity'):
                    cnt += ', %.0f%%' % (100*self.mean_percent_identity)
                lines.append(f'{indent}{name} ({cnt})')
            for c in self._children:
                lines.extend(c.taxonomy_tree_listing(count_threshold, indent_level = indent_level+1,
                                                     show_unbranched = show_unbranched))
        return lines
    def assign_mean_value(self, attribute_name, uid_to_value):
        for c in self._children:
            c.assign_mean_value(attribute_name, uid_to_value)
        value_sum = 0
        for c in self._children:
            value_sum += getattr(c, attribute_name) * c.count
        for uid in self._uniprot_ids:
            value_sum += uid_to_value[uid]
        mean_value = value_sum / self.count
        setattr(self, attribute_name, mean_value)

def _known_taxonomy_id(taxonomy_id):
    parents = _taxa_parents_array()
    return taxonomy_id >= 0 and taxonomy_id < len(parents) and parents[taxonomy_id] != -1

def _lineage(taxonomy_id):
    parents = _taxa_parents_array()
    lineage = [taxonomy_id]
    while True:
        tax_id = lineage[-1]
        p_id = parents[tax_id]
        if p_id == -1 or p_id == tax_id:
            break
        lineage.append(p_id)
    return lineage

_parents_array = None
def _taxa_parents_array(path = join(TAXONOMY_DATA_DIR, 'lineages.npy')):
    global _parents_array
    if _parents_array is None:
        import numpy
        _parents_array = numpy.load(path)
    return _parents_array

_taxonomy_names = None
def _taxonomy_id_to_name(tax_id, path = join(TAXONOMY_DATA_DIR, 'names.txt')):
    global _taxonomy_names
    if _taxonomy_names is None:
        _taxonomy_names = {}
        with open(path, 'r') as f:
            for line in f.readlines():
                fields = line.split('|')
                _taxonomy_names[int(fields[0].strip())] = fields[1].strip()
    return _taxonomy_names.get(tax_id)

_taxonomy_common_names = None
def _taxonomy_id_to_common_name(tax_id, path = join(TAXONOMY_DATA_DIR, 'common_names.txt')):
    global _taxonomy_common_names
    if _taxonomy_common_names is None:
        _taxonomy_common_names = {}
        with open(path, 'r') as f:
            for line in f.readlines():
                fields = line.split('|')
                _taxonomy_common_names[int(fields[0].strip())] = fields[1].strip()
    return _taxonomy_common_names.get(tax_id)
    

_taxonomy_ranks = None
def _taxonomy_id_to_rank(tax_id, path = join(TAXONOMY_DATA_DIR, 'ranks.txt')):
    global _taxonomy_ranks
    if _taxonomy_ranks is None:
        _taxonomy_ranks = {}
        with open(path, 'r') as f:
            for line in f.readlines():
                fields = line.split('|')
                _taxonomy_ranks[int(fields[0].strip())] = fields[1].strip()
    return _taxonomy_ranks.get(tax_id)
    
def msa_taxonomy(session, chain, show_tree = False, min_sequences = 0, show_unbranched = True,
                 percent_identity_divisor = 'min',
                 show_uniprot_ids = False, subalignment = None):
    tax_tree, uniprot_ids, uniprot_seqs, sequences = _taxonomy_tree(chain,
                                                                    percent_identity_divisor=percent_identity_divisor)

    n_uniparc = len([seq for seq in sequences if seq.name.startswith('UniRef100_UPI')])
    header = f'Sequence names {len(uniprot_ids)} uniprot ids, {n_uniparc} uniparc, {len(sequences)} sequences'
    log = session.logger
    log.info(header)

    if show_uniprot_ids:
        log.info(', '.join(uniprot_ids))

    if show_tree:
        lines = tax_tree.taxonomy_tree_listing(count_threshold=min_sequences, show_unbranched = show_unbranched)
        
        tree_list = '\n'.join(lines)
        log.info(tree_list)

    if subalignment:
        nodes = tax_tree.all_nodes()
        align_nodes = [node for node in nodes
                       if node._taxonomy_name == subalignment
                       or node._taxonomy_common_name == subalignment]
        align_uids = []
        for node in align_nodes:
            align_uids.extend(node._uniprot_ids)
        id_to_seq = dict(zip(uniprot_ids, uniprot_seqs))
        aseqs = [id_to_seq[uid] for uid in align_uids]
        aseqs.insert(0, chain)
        alignment = _show_alignment(session, aseqs, name = subalignment)
        alignment.associate(chain, chain)
        
def _taxonomy_tree(chain, percent_identity_divisor = 'min'):
    from .msas import _read_msa_alignment
    alignment = _read_msa_alignment(chain)
    if alignment is None:
        from chimerax.core.errors import UserError
        raise UserError(f'No MSA found for {chain}')

    sequences = alignment.seqs
    uniprot_ids = []
    uniprot_seqs = []
    for seq in sequences:
        name = seq.name
        if name.startswith('UniRef100_') and not name.startswith('UniRef100_UPI'):
            uniprot_ids.append(name[10:])
            uniprot_seqs.append(seq)
    from .taxonomy import uniprot_ids_to_taxonomy_ids, uniprot_ids_to_taxonomy_tree
#    tax_ids = uniprot_ids_to_taxonomy_ids(uniprot_ids)
    tax_tree = uniprot_ids_to_taxonomy_tree(uniprot_ids)
    uid_to_identity = _compute_sequence_identities(sequences[0], uniprot_seqs, uniprot_ids,
                                                   percent_identity_divisor = percent_identity_divisor)
    tax_tree.assign_mean_value('mean_percent_identity', uid_to_identity)

    return tax_tree, uniprot_ids, uniprot_seqs, sequences

def _show_alignment(session, sequences, name):
    alignment = session.alignments.new_alignment(sequences, name, auto_associate = False)
    return alignment

def _compute_sequence_identities(sequence, uniprot_seqs, uniprot_ids, percent_identity_divisor = 'min'):
    return {uid:_sequence_identity(sequence, useq, percent_identity_divisor)
            for uid, useq in zip(uniprot_ids, uniprot_seqs)}

def _sequence_identity(seq1, seq2, percent_identity_divisor = 'min'):
    from numpy import fromstring, uint8, count_nonzero
    c1, c2 = seq1.characters, seq2.characters
    gap = '-'
    length = min(len(c1), len(c2.replace(gap,''))) if percent_identity_divisor == 'min' else len(c1)
    return count_nonzero(fromstring(c1, dtype=uint8) == fromstring(c2, dtype=uint8)) / length

def register_msa_taxonomy_command(logger):
    from chimerax.core.commands import CmdDesc, register, BoolArg, IntArg, StringArg, EnumOf
    from chimerax.atomic import ChainArg

    desc = CmdDesc(
        required = [('chain', ChainArg)],
        keyword = [('show_tree', BoolArg),
                   ('min_sequences', IntArg),
                   ('show_unbranched', BoolArg),
                   ('percent_identity_divisor', EnumOf(['min', 'ref'])),
                   ('show_uniprot_ids', BoolArg),
                   ('subalignment', StringArg)],
        synopsis = 'Show UniProt taxonomy tree for an OpenFold MSA'
    )
    register('msa taxonomy', desc, msa_taxonomy, logger=logger)
