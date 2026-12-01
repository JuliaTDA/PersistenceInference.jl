"""
    IndependenceTestResult

HSIC permutation test result: `observed` is the biased HSIC V-statistic,
`pvalue` uses the Monte Carlo +1 correction, `null_distribution` stores
permuted statistics, and `n_perm` and `n_samples` record the design.
"""
struct IndependenceTestResult
    pvalue::Float64
    observed::Float64
    null_distribution::Vector{Float64}
    n_perm::Int
    n_samples::Int
end

function _validated_gram(matrix)
    n, m = size(matrix)
    n == m || throw(DimensionMismatch("Gram matrices must be square"))
    n >= 3 || throw(ArgumentError("at least three paired observations are required"))
    all(isfinite, matrix) || throw(ArgumentError("Gram matrices must be finite"))
    transposed = transpose(matrix)
    exact = matrix isa Matrix{Float64} && issymmetric(matrix)
    (exact || isapprox(matrix, transposed; atol=1e-10, rtol=1e-10)) ||
        throw(ArgumentError("Gram matrices must be symmetric"))
    k = if matrix isa Matrix{Float64}
        (matrix .+ transposed) ./ 2
    else
        Matrix{Float64}((matrix + transposed) / 2)
    end
    eigmin(Symmetric(k)) >= -1e-8 * max(1.0, maximum(abs, k)) ||
        throw(ArgumentError("kernels must produce positive semidefinite Gram matrices"))
    return k
end

_center_gram(k) = k .- mean(k; dims=1) .- mean(k; dims=2) .+ mean(k)

function _center_gram!(k)
    return k .= k .- mean(k; dims=1) .- mean(k; dims=2) .+ mean(k)
end

struct _PermutedGramProducts{P} <: AbstractVector{Float64}
    left::Matrix{Float64}
    right::Matrix{Float64}
    permutation::P
    scratch::Vector{Float64}
end

Base.size(products::_PermutedGramProducts) = (length(products.left),)
Base.IndexStyle(::Type{<:_PermutedGramProducts}) = IndexLinear()

@inline function Base.getindex(products::_PermutedGramProducts, index::Int)
    @boundscheck checkbounds(products, index)
    j, i = divrem(index - 1, size(products.left, 1))
    @inbounds return products.left[i + 1, j + 1] *
        products.right[products.permutation[i + 1], products.permutation[j + 1]]
end

# Use the dense sum's own split points and leaf reduction. Only materialize
# a subtree when it fits in scratch; otherwise let Base split it as usual.
function Base.mapreduce_impl(f::typeof(identity), op::typeof(Base.add_sum),
                            products::_PermutedGramProducts, first::Integer,
                            last::Integer, blocksize::Int)
    count = last - first + 1
    scratch = products.scratch
    if count > length(scratch)
        return invoke(Base.mapreduce_impl, Tuple{Any,Any,AbstractArray,Integer,Integer,Int},
                      f, op, products, first, last, blocksize)
    end
    left, right, perm = products.left, products.right, products.permutation
    n = length(perm)
    column, row = divrem(first - 1, n)
    column += 1
    row += 1
    offset = 0
    @inbounds while offset < count
        lastrow = min(n, row + count - offset - 1)
        target_column = perm[column]
        @simd for i in row:lastrow
            scratch[offset + i - row + 1] = left[i, column] * right[perm[i], target_column]
        end
        offset += lastrow - row + 1
        row = 1
        column += 1
    end
    return Base.mapreduce_impl(f, op, scratch, 1, count, blocksize)
end

"""
    independence_test(X, Y; kernel_x=SlicedWassersteinKernel(),
        kernel_y=SlicedWassersteinKernel(), n_perm=999, rng=Random.default_rng())
    independence_test(K::AbstractMatrix, L::AbstractMatrix; n_perm=999, rng=...)

Test independence of paired i.i.d. observations using the Hilbert-Schmidt
independence criterion (HSIC). Diagram samples use Sliced Wasserstein kernels
by default. Numeric observations may use a supplied kernel such as
`kernel_y=(x,y)->exp(-(x-y)^2/2)`. Matrix inputs are **Gram matrices**, not data
matrices. Kernels must be symmetric and positive semidefinite.

For centered Gram matrices, the statistic is `sum(Kc .* Lc)/n^2`. Permutations
jointly permute the rows and columns of L, breaking the pairing while preserving
each marginal. P-values use `(1 + count(null >= observed))/(n_perm + 1)`.
The permutation test controls size under independence/exchangeability; sensitivity
to all dependence alternatives additionally requires characteristic kernels.
No universal consistency claim is made for the default diagram kernel.
Do not permute individual points within one cloud as if they were independent
diagram observations. Time series require an appropriate block/randomization design.

Reference: Gretton et al. (2008), *A Kernel Statistical Test of Independence*,
https://papers.nips.cc/paper/2007/hash/d5cfead94f5350c12c322b5b664544c1-Abstract.html.
"""
function independence_test(K::AbstractMatrix, L::AbstractMatrix;
        n_perm::Integer=999, rng::Random.AbstractRNG=Random.default_rng())
    n_perm >= 1 || throw(ArgumentError("n_perm must be positive"))
    size(K) == size(L) || throw(DimensionMismatch("paired Gram matrices must agree"))
    kc, lc = _center_gram!(_validated_gram(K)), _center_gram!(_validated_gram(L))
    n = size(kc, 1)
    scratch = Vector{Float64}(undef, min(length(kc), 32_768))
    observed = sum(_PermutedGramProducts(kc, lc, 1:n, scratch)) / n^2
    nulls = Vector{Float64}(undef, n_perm)
    for b in 1:n_perm
        perm = randperm(rng, n)
        nulls[b] = sum(_PermutedGramProducts(kc, lc, perm, scratch)) / n^2
    end
    pvalue = (1 + count(>=(observed), nulls)) / (n_perm + 1)
    return IndependenceTestResult(pvalue, observed, nulls, Int(n_perm), n)
end

function independence_test(X::AbstractVector, Y::AbstractVector;
        kernel_x=SlicedWassersteinKernel(), kernel_y=SlicedWassersteinKernel(), kwargs...)
    length(X) == length(Y) || throw(DimensionMismatch("paired samples must agree"))
    K = _independence_gram(kernel_x, X)
    L = _independence_gram(kernel_y, Y)
    return independence_test(K, L; kwargs...)
end

_independence_gram(kernel, values) = [kernel(x, y) for x in values, y in values]

function _independence_gram(kernel::SlicedWassersteinKernel,
                            diagrams::AbstractVector{<:PersistenceDiagram})
    return kernel_matrix(kernel, diagrams)
end

function Base.show(io::IO, result::IndependenceTestResult)
    print(io, "IndependenceTestResult(n=", result.n_samples, ", HSIC=",
        result.observed, ", pvalue=", result.pvalue, ")")
end
