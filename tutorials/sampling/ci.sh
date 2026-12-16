# The sampling tutorial at reduced size, for tutorials/ci.sh: four points of
# each design (the tutorial's mesh is already coarse; a coarser one does not
# reach the steady-state trigger at every point)
sampling() {
    cp "$here/sampling/input.toml" "$here/sampling/"*.toml .
    for f in sobol.toml sobol_continued.toml; do
        sed -i.bak 's|^n = 16|n = 4|' "$f" && rm -f "$f.bak"
    done
    "$mallard" campaign run sobol.toml > run.log 2>&1
    "$mallard" campaign results sobol.toml >> run.log
    "$mallard" campaign run sobol_continued.toml >> run.log 2>&1
    "$mallard" campaign results sobol_continued.toml >> run.log
    python3 "$here/sampling/plot_sampling.py" . --out figures
}
