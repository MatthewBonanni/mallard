# The tracers tutorial at reduced size, for tutorials/ci.sh: the cylinder
# tutorial's coarse CI mesh, the flow to t = 4 and the tracers to t = 12 (no
# shedding yet; every file and figure is still written)
tracers() {
    cp "$here/tracers/flow.toml" "$here/tracers/input.toml" .
    gmsh "$here/cylinder/cylinder.geo" -2 -setnumber n_theta 48 -setnumber n_ring 8 \
        -setnumber dn0 0.02 -setnumber h_wake 0.3 -o cylinder.msh > gmsh.log
    set_key flow.toml t_stop 4.0
    set_key flow.toml time_interval 4.0
    mpi "$mallard" -i flow.toml > flow.log
    cp "$(ls solut/flow_*.restart | tail -n 1)" flow.restart
    sed -i.bak 's|^t_stop = .*|t_stop = 16.0|; s|^t_start = .*|t_start = 4.0|; s|^time_interval = 60.0|time_interval = 12.0|' \
        input.toml && rm -f input.toml.bak
    mpi "$mallard" -i input.toml > run.log
    python3 "$here/tracers/plot_tracers.py" . --t-start 4 --out figures
}
