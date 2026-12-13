# The campaigns tutorial at reduced size, for tutorials/ci.sh: two Reynolds
# numbers and three meshes, all coarser than the tutorial's, run for 4 time
# units (no shedding yet), with the QoIs' windows from t = 0
campaign() {
    cp "$here/cylinder/input.toml" "$here/cylinder/cylinder.geo" "$here/campaign/"*.toml .
    set_key input.toml t_stop 4.0
    set_key input.toml time_interval 2.0
    sed -i.bak -e 's|^prepare = .*|prepare = "gmsh cylinder.geo -2 -setnumber refine 0.5 -o cylinder.msh > gmsh.log"|' \
        -e 's|^values = \[60, .*|values = [60, 100]|' re_sweep.toml
    sed -i.bak -e 's|^values = \[1.4, 1.0, 0.7\]|values = [4.0, 3.0, 2.0]|' mesh_study.toml
    for f in re_sweep.toml mesh_study.toml; do
        sed -i.bak -e 's|^window = \[[0-9.]*, "end"\]|window = [0.0, "end"]|' "$f"
        rm -f "$f.bak"
    done
    python3 -m mallard.campaign run re_sweep.toml > run.log 2>&1
    python3 -m mallard.campaign results re_sweep.toml >> run.log
    python3 -m mallard.campaign run mesh_study.toml >> run.log 2>&1
    # Too short a run for a converging study: the command must run, whatever its verdict
    python3 -m mallard.campaign convergence mesh_study.toml >> run.log || [ $? -eq 1 ]
    python3 "$here/campaign/plot_campaign.py" . --out figures
}
