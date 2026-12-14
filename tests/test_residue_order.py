"""Regression: residue labels are not sequence positions."""
from pathlib import Path
import numpy as np
import pytest
import torch
from force_md.data.residue_order import residue_order
from force_md.data.adapters.mdcath import MdCathConfig, MdCathDataset
from force_md.heavy.domain_topology import load_domain_topology


def test_stable_chain_aware_mapping():
    labels, first, mapping = residue_order([72, 860, 72, 73, 72], ['A','A','A','A','B'])
    assert labels.tolist() == [72,860,73,72]
    assert first.tolist() == [0,1,3,4]
    assert mapping.tolist() == [0,1,0,2,3]


def test_real_nonmonotonic_residue_order():
    root = Path(__file__).resolve().parents[1] / 'data_rotation_v2/chunk_0000'
    domain = '1fwxA01'
    if not (root / f'mdcath_dataset_{domain}.h5').exists():
        pytest.skip('regression shard not present')
    reader = MdCathDataset(MdCathConfig(data_dir=str(root), load_plm=False), domains=[domain], build_index=False)
    try:
        topo = reader.topology_for(domain)
        assert topo.atom_order is None
        g = reader._open(domain)[domain]
        first = residue_order(g['resid'][:], g['chain'][:])[1]
        assert topo.resid_original.tolist() == g['resid'][:][first].tolist()
        np.testing.assert_array_equal(reader.sequence_tokens_for(domain), topo.residue_type)
        ht = load_domain_topology(str(root), domain)
        np.testing.assert_array_equal(ht.residue_index_raw.numpy(), topo.atom_to_residue)
        for frame in (0,146):
            x, f, valid = reader.load_frame_arrays(domain, '320', '0', frame)
            rawx = g['320']['0']['coords'][frame].astype(np.float64)
            np.testing.assert_allclose(x, rawx - rawx.mean(0))
            np.testing.assert_array_equal(f, g['320']['0']['forces'][frame])
            ff, mask = reader.load_force_arrays(domain, '320', '0', frame)
            np.testing.assert_array_equal(ff, f[topo.represented])
            bonds = ht.topology.bonds.numpy()
            assert np.linalg.norm(x[bonds[0]]-x[bonds[1]], axis=1).max() < 2
    finally:
        reader.close()


def test_esm2_rejects_same_length_wrong_sequence(tmp_path):
    from force_md.conditioning.esm2 import Esm2EmbeddingCache, Esm2Config
    cache = Esm2EmbeddingCache(tmp_path)
    cache.save('example', 'ACD', torch.zeros(3, 2), Esm2Config())
    assert cache.load('example', expect_sequence='ACD').shape == (3, 2)
    with pytest.raises(ValueError, match='sequence/order mismatch'):
        cache.load('example', expect_sequence='ADC')


def test_sequence_change_changes_esmc_cache_key():
    from force_md.heavy_flow.esmc_encoder import _sequence_hash
    assert _sequence_hash(torch.tensor([0,1,2])) != _sequence_hash(torch.tensor([0,2,1]))


def test_insertion_codes_keep_distinct_residues_and_stable_atoms():
    labels, first, mapping = residue_order(
        [102, 102, 102, 102, 102, 102], ['A', 'A', 'A', 'A', 'B', 'A'],
        [b' ', b'A', b'', b'A', b'A', b'B'],
    )
    assert labels.tolist() == [102, 102, 102, 102]
    assert first.tolist() == [0, 1, 4, 5]
    assert mapping.tolist() == [0, 1, 0, 1, 2, 3]
    with pytest.raises(ValueError, match='insertion_code'):
        residue_order([1, 2], ['A', 'A'], [''])


def test_pdb_insertion_column_and_record_validation():
    from force_md.data.residue_order import pdb_insertion_codes
    text = ('ATOM      1  CA  SER 0 102      0.000   0.000   0.000\n'
            'ATOM      2  CA  LEU 0 102A     0.000   0.000   0.000\n')
    assert pdb_insertion_codes(text.encode(), 2).tolist() == ['', 'A']
    with pytest.raises(ValueError, match='PDB ATOM'):
        pdb_insertion_codes(text, 3)
    with pytest.raises(ValueError, match='column 27'):
        pdb_insertion_codes('ATOM short', 1)


def test_real_insertion_code_mapping():
    from scripts.precompute_esm2 import domain_sequences
    from force_md.data.residue_constants import one_letter
    root = Path(__file__).resolve().parents[1] / 'data_rotation_v2/chunk_0002'
    domain = '1stfI00'
    shard = root / f'mdcath_dataset_{domain}.h5'
    if not shard.exists():
        pytest.skip('regression shard not present')
    reader = MdCathDataset(MdCathConfig(data_dir=str(root), load_plm=False), domains=[domain], build_index=False)
    try:
        topo = reader.topology_for(domain)
        assert topo.num_residues == 98
        assert topo.atom_order is None
        g = reader._open(domain)[domain]
        lines = [s for s in g['pdbProteinAtoms'][()].decode().splitlines() if s.startswith('ATOM')]
        raw_ca = np.array([i for i, s in enumerate(lines) if s[12:16].strip() == 'CA'])
        np.testing.assert_array_equal(topo.ca_index, raw_ca)
        np.testing.assert_array_equal(reader.sequence_tokens_for(domain), topo.residue_type)
        expected_sequence = ''.join(one_letter(lines[i][17:20].strip()) for i in raw_ca)
        assert domain_sequences([str(shard)])[domain] == expected_sequence
        ht = load_domain_topology(str(root), domain)
        np.testing.assert_array_equal(ht.residue_index_raw.numpy(), topo.atom_to_residue)
        ht.verify_against(torch.tensor(topo.atomic_number[topo.represented]),
                          torch.tensor(topo.atom_name_ids[topo.represented]))
        x, f, _ = reader.load_frame_arrays(domain, '320', '0', 0)
        rawx = g['320']['0']['coords'][0].astype(np.float64)
        np.testing.assert_allclose(x, rawx - rawx.mean(0))
        np.testing.assert_array_equal(f, g['320']['0']['forces'][0])
        selected_f, _ = reader.load_force_arrays(domain, '320', '0', 0)
        np.testing.assert_array_equal(selected_f, f[topo.represented])
        assert np.linalg.norm(np.diff(x[topo.ca_index], axis=0), axis=1).max() < 4.01
        bonds = ht.topology.bonds.numpy()
        assert np.linalg.norm(x[bonds[0]] - x[bonds[1]], axis=1).max() < 2
    finally:
        reader.close()
