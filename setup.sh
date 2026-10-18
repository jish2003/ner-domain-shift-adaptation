export GROUP_DIR=/project2/xiangren_1987/group24
module load conda
eval "$(conda shell.bash hook)"
conda activate $GROUP_DIR/envs/nlp544
export PATH=$GROUP_DIR/envs/nlp544/bin:$PATH
export HF_HOME=$GROUP_DIR/hf_cache
export PYTHONNOUSERSITE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
umask 007
