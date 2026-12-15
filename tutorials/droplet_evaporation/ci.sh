# The single-droplet evaporation tutorial, at full size (seconds) and with its
# checks: the d^2 slope and wet-bulb temperature against the model, the
# Ranz & Marshall measurements, and the heat-up of the droplet released colder
droplet_evaporation() {
    cp "$here/droplet_evaporation/input.toml" .
    set_key input.toml mechanism "\"$here/../mechanisms/h2o2.yaml\""
    mpi "$mallard" -i input.toml > run.log
    mkdir -p cold
    sed 's/^temperature = 282.0/temperature = 275.0/' input.toml > cold/input.toml
    (cd cold && mpi "$mallard" -i input.toml > run.log)
    python3 "$here/droplet_evaporation/plot_droplet.py" . --cold cold --check --out figures
}
