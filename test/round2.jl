using Statistics: mean
using LinearAlgebra: I, diag
using TDAPersistenceDiagrams: PersistenceInterval, SlicedWassersteinKernel

@testset "finite-grid simultaneous confidence bands" begin
    values = [0.0 2.0 5.0; 2.0 4.0 5.0]
    a = multiplier_bootstrap(values; n_boot=20_000, rng=Xoshiro(101))
    @test a.estimate == [1.0, 3.0, 5.0]
    @test a.lower[1] - a.estimate[1] ≈ a.lower[2] - a.estimate[2]
    @test a.lower[3] == a.upper[3] == 5.0
    # In the two-observation case the standardized supremum is |N(0,1)|.
    # This verifies the centering, sqrt(n) normalization and quantile jointly.
    @test abs(a.critical_value - 1.959963984540054) < 0.045
    @test a.upper[1] - a.estimate[1] ≈ a.critical_value / sqrt(2)
    b = multiplier_bootstrap(values; n_boot=20_000, rng=Xoshiro(101))
    @test a.maxima == b.maxima
    s = multiplier_bootstrap(values; studentize=true, rng=Xoshiro(101), n_boot=20_000)
    @test s.upper ≈ a.upper
    @test s.studentized
    c = confidence_band(values; method=:bootstrap, n_boot=100, rng=Xoshiro(1))
    @test c.method == :bootstrap
    @test all(x -> x in (0.0, sqrt(2)), c.maxima)
    @test sprint(show, c) isa String

    diagrams = [PersistenceDiagram([(0.0, 2.0), (0.5, 1.5), (0.0, Inf)]; dim=1)
        for _ in 1:3]
    landscape = confidence_band(diagrams; grid=[0.0, 0.5, 1.0, 2.0], n_boot=5)
    @test landscape.estimate == [0.0, 0.5, 1.0, 0.0]
    @test landscape.lower == landscape.upper == landscape.estimate
    second = confidence_band(diagrams; grid=[0.0, 0.5, 1.0, 2.0], k=2, n_boot=5)
    @test second.estimate == [0.0, 0.0, 0.5, 0.0]
    betti = confidence_band(diagrams; grid=[0.0, 0.5, 1.0, 1.5, 2.0],
        representation=:betti, n_boot=5)
    @test betti.estimate == [2.0, 3.0, 3.0, 2.0, 1.0]
    empty_diagrams = [PersistenceDiagram(PersistenceInterval[]; dim=1) for _ in 1:2]
    @test all(iszero, confidence_band(empty_diagrams; grid=[0.0, 1.0]).upper)
    @test_throws ArgumentError confidence_band(ones(1, 2))
    @test_throws ArgumentError confidence_band(ones(2, 0))
    @test_throws ArgumentError confidence_band(values; alpha=0)
    @test_throws ArgumentError confidence_band(values; n_boot=0)
    @test_throws ArgumentError confidence_band(values; grid=[2, 1, 0])
    @test_throws ArgumentError confidence_band(values; grid=[0, 0, 1])
    @test_throws ArgumentError confidence_band(values; method=:pointwise)
    @test_throws DimensionMismatch confidence_band(values; grid=[1, 2])
    @test_throws ArgumentError confidence_band([NaN 1; 2 3])
    @test_throws ArgumentError confidence_band(diagrams; grid=[1.0], k=0)
    @test_throws ArgumentError confidence_band(diagrams; grid=[1.0], representation=:other)
    @test_throws ArgumentError confidence_band([diagrams[1],
        PersistenceDiagram([(0.0, 2.0)]; dim=0)]; grid=[1.0])
end

@testset "Confidence bands preserve each seeded maximum" begin
    fixture = Xoshiro(72011)
    for n in (2, 16, 17, 513), studentize in (true, false)
        samples = randn(fixture, Float32, n, 7)
        samples[:, 1] .= 3
        values, _, estimate, centered, _, norms =
            PersistenceInference._band_inputs(samples, 1:7, 7, 0.05, studentize)
        for method in (:bootstrap, :multiplier)
            before, after = Xoshiro(490123), Xoshiro(490123)
            expected = map(1:7) do _
                process = if method === :multiplier
                    vec(transpose(centered) * randn(before, n)) / sqrt(n)
                else
                    resampled = values[rand(before, 1:n, n), :]
                    sqrt(n) .* (vec(mean(resampled; dims=1)) .- estimate)
                end
                return maximum(abs.(process ./ norms))
            end
            result = confidence_band(samples; method, studentize, rng=after, n_boot=7)
            @test isequal(result.maxima, expected)
            @test rand(before, UInt64) == rand(after, UInt64)
        end
    end
end

@testset "maximum finite persistence under a global null" begin
    observed = PersistenceDiagram([(0.0, 3.0), (0.0, 0.1), (0.0, Inf)]; dim=1)
    r = max_persistence_significance(observed, fill(0.5, 99))
    @test r.pvalue == 0.01
    @test r.observed == 3.0
    @test r.threshold == 0.5
    @test r.interval_pvalues == [0.01, 1.0, 1.0]
    @test length(significant(r)) == 1
    @test persistence(only(significant(r))) == 3.0
    @test sprint(show, r) isa String
    @test max_persistence_significance(observed, [0.5]; alpha=0.05).threshold == Inf
    tied = max_persistence_significance(observed, fill(3.0, 99))
    @test tied.pvalue == 1.0
    @test isempty(significant(tied))
    nulls = [PersistenceDiagram([(0.0, 0.5)]; dim=1) for _ in 1:99]
    @test max_persistence_significance(observed, nulls).null_maxima == r.null_maxima
    @test max_persistence_significance(PersistenceDiagram(PersistenceInterval[]),
        [0.1, 0.2]).pvalue == 1.0
    for alpha in (0.01, 0.05, 0.1, 0.5), b in (9, 19, 99), value in 0:0.5:(b + 1)
        result = max_persistence_significance(PersistenceDiagram([(0.0, value)]),
            collect(1.0:b); alpha=alpha)
        @test (result.pvalue <= alpha) == (value > result.threshold)
    end
    @test_throws ArgumentError max_persistence_significance(observed, Float64[])
    @test_throws ArgumentError max_persistence_significance(observed, [NaN])
    @test_throws ArgumentError max_persistence_significance(observed, [-1.0])
    @test_throws ArgumentError max_persistence_significance(observed, [1.0]; alpha=1)
    cloud = [(0.0, 0.0), (1.0, 0.0), (0.0, 2.0)]
    sampler = (rng, n) -> [(rand(rng), rand(rng)) for _ in 1:n]
    a = max_persistence_significance(cloud; null_sampler=sampler, n_null=5,
        dim=0, rng=Xoshiro(15))
    b = max_persistence_significance(cloud; null_sampler=sampler, n_null=5,
        dim=0, rng=Xoshiro(15))
    @test a.null_maxima == b.null_maxima
    @test 0 < a.pvalue <= 1
    @test_throws ArgumentError max_persistence_significance(cloud;
        null_sampler=(rng,n)->cloud[1:2], n_null=1)
end

@testset "HSIC paired-sample independence" begin
    x = collect(range(-2.0, 2.0; length=30))
    kernel = (a,b) -> exp(-(a-b)^2 / 2)
    K = [kernel(a,b) for a in x, b in x]
    result = independence_test(x, x; kernel_x=kernel, kernel_y=kernel,
        n_perm=199, rng=Xoshiro(17))
    @test result.pvalue <= 0.01
    @test result.n_samples == 30
    H = Matrix{Float64}(I, 30, 30) .- 1 / 30
    # Independent matrix identity: biased HSIC = tr(K H L H) / n².
    @test result.observed ≈ sum(diag(K * H * K * H)) / 30^2
    repeated = independence_test(K, K; n_perm=199, rng=Xoshiro(17))
    @test repeated.null_distribution == result.null_distribution
    @test sprint(show, repeated) isa String
    constant = independence_test(K, ones(30,30); n_perm=9)
    @test constant.pvalue == 1.0
    @test constant.observed == 0.0
    diagrams = [PersistenceDiagram([(0.0, 0.5 + i / 30)]; dim=1) for i in 1:30]
    @test independence_test(diagrams, diagrams; n_perm=19, rng=Xoshiro(2)).pvalue <= 0.1
    @test_throws ArgumentError independence_test(K, K; n_perm=0)
    @test_throws DimensionMismatch independence_test(K, K[1:3,1:3])
    @test_throws ArgumentError independence_test(ones(2,2), ones(2,2))
    @test_throws ArgumentError independence_test([1.0 2 0; 0 1 0; 0 0 1], ones(3,3))
    @test_throws ArgumentError independence_test([1.0 2 0; 2 1 0; 0 0 1], ones(3,3))
    @test_throws ArgumentError independence_test(fill(NaN,3,3), ones(3,3))
end

@testset "HSIC permutations preserve the dense reduction" begin
    fixture = Xoshiro(51782)
    X, Y = randn(fixture, Float32, 65, 9), randn(fixture, Float32, 65, 7)
    K, L = X * X' + 0.25f0I, Y * Y' + 0.25f0I
    kc = PersistenceInference._center_gram(PersistenceInference._validated_gram(K))
    lc = PersistenceInference._center_gram(PersistenceInference._validated_gram(L))
    before, after = Xoshiro(52099), Xoshiro(52099)
    expected = map(1:13) do _
        perm = randperm(before, 65)
        return sum(kc .* lc[perm, perm]) / 65^2
    end
    result = independence_test(K, L; n_perm=13, rng=after)
    @test isequal(result.observed, sum(kc .* lc) / 65^2)
    @test isequal(result.null_distribution, expected)
    @test rand(before, UInt64) == rand(after, UInt64)
end

@testset "HSIC panels preserve Gram inputs and the seeded null" begin
    fixture = Xoshiro(71523)
    for n in (3, 181, 257, 513)
        X, Y = randn(fixture, n, 7), randn(fixture, n, 5)
        K, L = X * X' + 0.25I, Y * Y' + 0.25I
        K[1, 2] += 1e-12 # Exercise the approximate-symmetry validation path.
        saved_K, saved_L = copy(K), copy(L)
        function reference_center(matrix)
            k = Matrix{Float64}((matrix + transpose(matrix)) / 2)
            return k .- mean(k; dims=1) .- mean(k; dims=2) .+ mean(k)
        end
        kc, lc = reference_center(K), reference_center(L)
        before, after = Xoshiro(12053), Xoshiro(12053)
        expected = map(1:7) do _
            perm = randperm(before, n)
            return sum(kc .* lc[perm, perm]) / n^2
        end
        observed = sum(kc .* lc) / n^2
        result = independence_test(K, L; n_perm=7, rng=after)
        @test isequal(result.observed, observed)
        @test isequal(result.null_distribution, expected)
        @test result.pvalue == (1 + count(>=(observed), expected)) / 8
        @test rand(before, UInt64) == rand(after, UInt64)
        @test isequal(K, saved_K)
        @test isequal(L, saved_L)
    end
end

@testset "HSIC reuses sliced diagram projections" begin
    X = [
        PersistenceDiagram(Tuple{Float64,Float64}[]),
        PersistenceDiagram([(0.0, Inf)]),
        PersistenceDiagram([(0.0, 0.5), (0.25, 0.75)]),
        PersistenceDiagram([(0.0, 0.5), (0.25, 0.75)]),
        PersistenceDiagram([(0.5, 0.75), (1.0, 1.25)]),
    ]
    Y = X[[2, 4, 1, 5, 3]]
    kernel = SlicedWassersteinKernel(; slices=7, bandwidth=0.75)
    gram(data) = [kernel(x, y) for x in data, y in data]
    expected = independence_test(gram(X), gram(Y); n_perm=13, rng=Xoshiro(7053))
    result = independence_test(X, Y; kernel_x=kernel, kernel_y=kernel,
                               n_perm=13, rng=Xoshiro(7053))
    @test isequal(result.observed, expected.observed)
    @test isequal(result.null_distribution, expected.null_distribution)
    @test isequal(result.pvalue, expected.pvalue)
end
