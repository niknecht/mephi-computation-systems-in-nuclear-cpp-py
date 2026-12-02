# Var 4

import numpy
from numpy.typing import NDArray
Ay:NDArray[numpy.float64] =\
        numpy.array([numpy.hstack([1., row]) for row in\
        (numpy.loadtxt("./2/data_04.csv", delimiter=",", skiprows=1)).tolist()])

A = Ay[:, :-1]
y = Ay[:, -1:]

bad_alpha,_,_,_ = numpy.linalg.lstsq(A, y) # alpha delta gamma shtrikh betta alpha gamma shtrikh delta alpha betta shtrikh delta alpha gamma shtrikh

print(bad_alpha)
print("Ooops, some of these look to be negative! Negative bias is fine, but negative correlation with lamp energy but positive with lamp hours is not.")

# Singular: A = U*Sigma*V^* singular numbers: eigenvalues of Sigma, singular vectors = eigenvectors of A*A^T

norms = numpy.linalg.norm(A, axis=0)
A_norm = A / norms

print("rank(A):", numpy.linalg.matrix_rank(A))
print("singular values of A:", numpy.linalg.svd(A, compute_uv=False))
print("rank(normalized A):", numpy.linalg.matrix_rank(A_norm))
print("singular values of normalized A:",
      numpy.linalg.svd(A_norm, compute_uv=False))
print("condition number of normalized A:", numpy.linalg.cond(A_norm))

A_not_nearly_degenerate = numpy.delete(A_norm, 4, axis=1) # We cut out the total water column as that is a sum and adds e-16 singular val
A_not_nearly_degenerate = numpy.delete(A_not_nearly_degenerate, 5, axis=1) # We also cut out the lamp energy as that nearly matches hours times C

print("rank(A_not_nearly_degenerate):", numpy.linalg.matrix_rank(A_not_nearly_degenerate))
print("singular values of A_not_nearly_degenerate:", numpy.linalg.svd(A_not_nearly_degenerate, compute_uv=False))
print("condition number of not_nearly_degenerate A:", numpy.linalg.cond(A_not_nearly_degenerate))

alpha,_,_,_ = numpy.linalg.lstsq(A_not_nearly_degenerate, y, rcond=None)

print(alpha)

print(f"The final answer is: {alpha[4]}") # alpha is format (alpha0, alpha1, alpha2, alpha3, alpha5, alpha7)
