# Dataset preprocessing

PIDSMaker downloads preprocessed versions of all its datasets (`pidsmaker download`, see the [installation guide](https://ubc-provenance.github.io/PIDSMaker/getting-started/installation/)).

If you want to install a dataset by yourself, we provide our preprocessing scripts to install those datasets. 
Follow the guidelines [here](https://ubc-provenance.github.io/PIDSMaker/getting-started/from-scratch/).

This includes the network datasets (LANL and the network flows of OpTC), built from the preprocessed files of [LARES](https://github.com/TristanBilot/lares).

## Building a dataset

The scripts write a Parquet dataset to `<datasets_dir>/<database>/`, where PIDSMaker reads it:
`<datasets_dir>` is `--datasets_dir`, or `$PIDSMAKER_DATASETS_DIR`, or
`~/.cache/pidsmaker/datasets` by default, and `<database>` the database of the dataset in
`pidsmaker/config/config.py` (e.g. `cadets_e3`). An existing dataset is only replaced with
`--overwrite`. The dataset is written to `<database>.tmp`, renamed when complete.

```shell
# DARPA TC E3 (CADETS_E3, THEIA_E3) and E5 (CADETS_E5, THEIA_E5): the files listed in
# darpa_tc/filelist.py, in --raw_dir (default: /data/)
python dataset_preprocessing/darpa_tc/build_dataset_e3.py orthrus CADETS_E3 --raw_dir /data/
python dataset_preprocessing/darpa_tc/build_dataset_e5.py orthrus CADETS_E5 --raw_dir /data/

# Optional tables read by CAPTAIN with `--training.captain.event_details=True` and
# `--training.captain.process_ids=True`, added to an existing CADETS_E3 or THEIA_E3 dataset from the
# same files. If they are built again, run CAPTAIN with `--force_restart=training`
python dataset_preprocessing/darpa_tc/add_event_details.py CADETS_E3 --raw_dir /data/

# DARPA OpTC (optc_h051, optc_h201, optc_h501): all the files of --raw_dir (default: /data/)
python dataset_preprocessing/optc/build_dataset_optc.py orthrus optc_h051 --raw_dir /data/

# LANL, from the files of LARES (add --with_flows for the network flows), or from the raw files
python dataset_preprocessing/lanl/build_dataset_lanl.py LANL --lares_dir /data/lanl_optc_datasets/LANL/preprocessed
python dataset_preprocessing/lanl/build_dataset_lanl.py LANL --auth_file /data/auth.txt.gz --redteam_file /data/redteam.txt.gz

# Network flows of OpTC, from the files of LARES (read by --num_workers processes)
python dataset_preprocessing/optc/build_dataset_optc_net.py OPTC_NET --lares_dir /data/lanl_optc_datasets/OPTC/preprocessed
```

The datasets have the tables and columns of the published ones (see
`pidsmaker/utils/dataset_writer.py`): events are sorted by `timestamp_rec, event_uuid`, and the
rows of node tables are in the order in which the scripts write them.

## Fixing the netflows of a dataset

`darpa_tc/fix_netflow_remote.py` writes version 2 of CLEARSCOPE_E3, CLEARSCOPE_E5 and TRACE_E3 (the
datasets of Hugging Face): their netflows had the first two characters of their UUID as remote
address and port in version 1. It reads the remote address and port of each netflow from the raw
logs (JSON, the `*.json.tar.gz` archives of the release, or Avro `*.bin.gz` with `pip install
fastavro`), checks that every netflow is in them with the same local address and port, and changes
nothing else:

```shell
python dataset_preprocessing/darpa_tc/fix_netflow_remote.py --dataset_dir <datasets_dir>/clearscope_e3 \
    --raw /data/clearscope_e3/*.json.tar.gz --out /data/fixed/clearscope_e3
python dataset_preprocessing/darpa_tc/fix_netflow_remote.py --dataset_dir <datasets_dir>/clearscope_e5 \
    --raw /data/clearscope_e5/*.bin*.gz --avro_schema /data/clearscope_e5/TCCDMDatum.avsc --out /data/fixed/clearscope_e5
```
