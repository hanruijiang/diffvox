import torch
import numpy as np
from functools import reduce
from math import prod
from operator import mul


def get_chunks(keys, original_shapes):
    (position, _), *_ = filter(lambda i_k: "U.original" in i_k[1], enumerate(keys))
    selected_chunks = [prod(shape) for shape in original_shapes]
    U_matrix_shape = original_shapes[position]
    n, m = U_matrix_shape
    selected_chunks[position] = np.triu_indices(n, k=1, m=m)[0].size
    return selected_chunks, position, U_matrix_shape


def vec2statedict(
    x: torch.Tensor,
    keys,
    original_shapes,
    selected_chunks,
    position,
    U_matrix_shape,
):
    chunks = list(torch.split(x, selected_chunks))
    U = x.new_zeros(reduce(mul, U_matrix_shape))
    U[
        np.ravel_multi_index(
            np.triu_indices(n=U_matrix_shape[0], k=1, m=U_matrix_shape[1]),
            U_matrix_shape,
        )
    ] = chunks[position]
    chunks[position] = U

    state_dict = dict(
        zip(
            keys,
            map(lambda x, shape: x.reshape(*shape), chunks, original_shapes),
        )
    )
    return state_dict
