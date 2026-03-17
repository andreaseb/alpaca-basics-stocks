#!/bin/bash

if [[ -n $CI_PROJECT_DIR ]];then
    set -e
fi

OLD_PWD=$( pwd )
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
cd "$SCRIPT_DIR" || exit 1

if [[ ! -d venv ]]; then
    python3.11 -m venv venv
fi

source venv/bin/activate

python3.11 -m pip install --upgrade pip setuptools build twine pip-tools

pip-compile --output-file=requirements.txt requirements.in
python3.11 -m pip install -r requirements.txt

cd "$OLD_PWD" || exit 1
unset OLD_PWD
