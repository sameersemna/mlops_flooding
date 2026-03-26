#!/bin/bash
export PYTHONPATH=/home/sameer/Public/Shared/Work/Projects/DataScientest/jul25_bmlops_flooding/src:$PYTHONPATH
uvicorn src.main:app --host 0.0.0.0 --port 8089 --reload