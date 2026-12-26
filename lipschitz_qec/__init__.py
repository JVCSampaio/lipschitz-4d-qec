"""
4D Lipschitz Quaternion Toric Codes (lipschitz-4d-qec).
"""
from .algebra import (
    SECTORS_4D,
    quaternion_mat,
    quaternion_l1_bivector_area,
    smith_normal_form_diag,
    hermite_normal_form,
    build_lattice_quotient_group,
    build_4d_toric_quotient,
    verify_hodge_self_duality,
    verify_depth1_fold_gates,
    count_4_cycles,
)
from .barriers import exact_subset_dp_barrier
from .circuits import (
    DEPTH8_T8,
    build_depth8_memory_circuit,
    build_flagged_mcmr_baby_koszul,
)
from .aod_compiler import (
    build_orthogonal_sheared_lattice,
    build_regular_square_lattice,
    verify_zero_ghost_spots,
    count_subset_ghost_collisions,
    solve_exact_aod_waves,
    shuttling_time_us,
)

__version__ = "0.2.0"
