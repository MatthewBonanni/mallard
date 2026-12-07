# The single-droplet evaporation tutorial, at full size (seconds) and with its
# checks: the d^2 slope and wet-bulb temperature against the model, the heat-up
# and the comparison with Ranz & Marshall's measurements
droplet_evaporation() {
    cp "$here/droplet_evaporation/input.toml" .
    set_key input.toml mechanism "\"$here/../mechanisms/h2o2.yaml\""
    mpi "$mallard" -i input.toml > run.log
    python3 "$here/droplet_evaporation/plot_droplet.py" . --check --out figures
}
