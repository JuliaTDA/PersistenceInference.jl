using Documenter
using PersistenceInference

DocMeta.setdocmeta!(PersistenceInference, :DocTestSetup,
                    :(using PersistenceInference); recursive = true)

include("site.jl")

repo = "github.com/JuliaTDA/PersistenceInference.jl"
branch = "main"
publish = get(ENV, "JULIATDA_DOCS_DEPLOY", "false") == "true"
previews = false
format = julia_tda_format(repo, branch, "Measure resampling variability, build confidence bands and test topological summaries against explicit null models."; publish, previews)

makedocs(;
    root=@__DIR__,
    modules = [PersistenceInference],
    sitename = "PersistenceInference.jl",
    authors = "G. Vituri and contributors",
    # The docstrings' worked examples use random data and recompute persistent
    # homology, so they are illustrative rather than doctests; skip doctesting.
    doctest = false,
    format,
    pages = [
        "Home" => "index.md",
        "How variable is the average loop?" => "examples/landscape_study.md",
        "Point-cloud inference" => "point_clouds.md",
        "Functional confidence bands" => "functional_inference.md",
        "Null maxima and independence" => "hypothesis_tests.md",
        "Practical choices and validation" => "practical.md",
        "API reference" => "api.md",
    ],
)

build = joinpath(@__DIR__, "build")
finish_julia_tda_docs(build)

if format.deploy_decision.all_ok
    DocumenterVitepress.deploydocs(; root=@__DIR__, repo, target=build, devbranch=branch, push_preview=previews)
end
