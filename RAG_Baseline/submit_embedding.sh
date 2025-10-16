#!/bin/bash
#SBATCH --job-name=recop_embed         # Job name for ReCOP embedding
#SBATCH --partition=gpu,gpu-preempt    # Try 'gpu' first, then 'gpu-preempt'
#SBATCH --qos=short                    # Use 'short' QOS for higher priority (max 4h)
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16             # CPUs for data loading
#SBATCH --mem=64G                      # Memory for loading dataset and embeddings
#SBATCH --time=03:59:00                # Max time for 'short' QOS
#SBATCH --output=logs/recop_embed_%j.out # Log output to a 'logs' directory
#SBATCH --error=logs/recop_embed_%j.err  # Log errors to a 'logs' directory
#SBATCH --gpus=1
#SBATCH --constraint="a100"            # Optimized for modern GPUs

# Job information
echo "==============================================="
echo "ReCOP Dataset Embedding Job"
echo "==============================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Job Name: $SLURM_JOB_NAME"
echo "Node: $SLURMD_NODENAME"
echo "Start Time: $(date)"
echo "Working Directory: $(pwd)"
echo "SLURM_GPUS: ${SLURM_GPUS:-not set}"
echo "SLURM_GPUS_ON_NODE: ${SLURM_GPUS_ON_NODE:-not set}"
echo "SLURM_GPU_BIND: ${SLURM_GPU_BIND:-not set}"
echo "==============================================="

# Create logs directory if it doesn't exist
mkdir -p logs

# Load required modules (adjust based on your cluster's module system)
echo "Loading required modules..."
module purge 2>/dev/null || true

# Try to load CUDA modules (common names on different clusters)
CUDA_LOADED=false
CUDA_MODULES=("cuda/12.1" "cuda/11.8" "cuda" "CUDA/12.1" "CUDA/11.8" "nvidia/cuda/12.1" "nvidia/cuda/11.8")

for cuda_module in "${CUDA_MODULES[@]}"; do
    if module load "$cuda_module" 2>/dev/null; then
        echo "✅ Loaded CUDA module: $cuda_module"
        CUDA_LOADED=true
        break
    fi
done

if [ "$CUDA_LOADED" = false ]; then
    echo "⚠️  Warning: Could not load CUDA module. Trying without explicit module loading."
    echo "Available modules containing 'cuda':"
    module avail cuda 2>&1 | head -10 || echo "Module system not available or no cuda modules found"
fi

# Try to load GCC if available (some clusters need compatible GCC for CUDA)
GCC_MODULES=("gcc/9.3.0" "gcc/11.2.0" "gcc/12.1.0" "gcc" "GCC/11.2.0")
for gcc_module in "${GCC_MODULES[@]}"; do
    if module load "$gcc_module" 2>/dev/null; then
        echo "✅ Loaded GCC module: $gcc_module"
        break
    fi
done

# Initialize conda using the module system
echo "Loading conda module..."
module load conda/latest

if [ $? -ne 0 ]; then
    echo "ERROR: Failed to load conda module"
    exit 1
fi

echo "✅ Conda module loaded"
conda --version

# Check if environment exists, create if it doesn't
ENV_NAME="recop-rag"
echo "Checking for conda environment: $ENV_NAME"

if conda env list | grep -q "^${ENV_NAME} "; then
    echo "✅ Environment '$ENV_NAME' already exists"
else
    echo "Environment '$ENV_NAME' not found. Creating it now..."

    # Check if environment.yml exists
    if [ ! -f "environment.yml" ]; then
        echo "ERROR: environment.yml not found in current directory"
        echo "Current directory: $(pwd)"
        ls -la
        exit 1
    fi

    echo "Creating conda environment from environment.yml..."
    conda env create -f environment.yml

    if [ $? -ne 0 ]; then
        echo "ERROR: Failed to create conda environment"
        exit 1
    fi

    echo "✅ Successfully created environment: $ENV_NAME"
fi

# List available environments
echo "Available conda environments:"
conda env list

# Activate the environment
echo "Activating conda environment: $ENV_NAME"
conda activate $ENV_NAME

if [ $? -ne 0 ]; then
    echo "ERROR: Failed to activate conda environment '$ENV_NAME'"
    exit 1
fi

echo "✅ Successfully activated environment: $ENV_NAME"

# Verify environment
echo "Python path: $(which python)"
echo "Conda environment: $CONDA_DEFAULT_ENV"

# Check GPU availability and CUDA setup
echo "==============================================="
echo "GPU AND CUDA DIAGNOSTICS"
echo "==============================================="

# Check if nvidia-smi is available
if command -v nvidia-smi &> /dev/null; then
    echo "nvidia-smi found, checking GPU status..."
    nvidia-smi
    echo ""

    # Check CUDA_VISIBLE_DEVICES
    echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-not set}"
    echo "SLURM_GPUS: ${SLURM_GPUS:-not set}"
    echo "SLURM_GPUS_ON_NODE: ${SLURM_GPUS_ON_NODE:-not set}"

    # Check GPU count
    GPU_COUNT=$(nvidia-smi --list-gpus | wc -l)
    echo "Number of GPUs detected: $GPU_COUNT"

    if [ "$GPU_COUNT" -eq 0 ]; then
        echo "ERROR: No GPUs detected by nvidia-smi"
        echo "This may be a SLURM allocation issue"
        exit 1
    fi
else
    echo "ERROR: nvidia-smi not found"
    echo "NVIDIA drivers may not be installed or loaded"
    exit 1
fi

# Test CUDA with Python
echo "Testing CUDA availability with Python..."
python -c "
import sys
print(f'Python executable: {sys.executable}')

try:
    import torch
    print(f'PyTorch version: {torch.__version__}')
    print(f'CUDA available: {torch.cuda.is_available()}')
    if torch.cuda.is_available():
        print(f'CUDA version: {torch.version.cuda}')
        print(f'cuDNN version: {torch.backends.cudnn.version()}')
        print(f'Number of GPUs: {torch.cuda.device_count()}')
        for i in range(torch.cuda.device_count()):
            print(f'GPU {i}: {torch.cuda.get_device_name(i)}')
            print(f'GPU {i} Memory: {torch.cuda.get_device_properties(i).total_memory / 1024**3:.1f} GB')
    else:
        print('CUDA not available to PyTorch')
        print('Checking CUDA compilation...')
        print(f'PyTorch built with CUDA: {torch.version.cuda is not None}')
        sys.exit(1)
except ImportError as e:
    print(f'Error importing torch: {e}')
    sys.exit(1)
"

if [ $? -ne 0 ]; then
    echo "ERROR: CUDA not properly available to PyTorch"
    exit 1
fi

echo "✅ GPU and CUDA checks passed"
echo "==============================================="

# Set environment variables
export CUDA_VISIBLE_DEVICES=0
export PYTHONUNBUFFERED=1

# Additional CUDA environment variables
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH

# Try to find CUDA installation if not set
if [ ! -d "$CUDA_HOME" ]; then
    CUDA_PATHS=("/usr/local/cuda" "/opt/cuda" "/usr/cuda" "/software/cuda" "/apps/cuda")
    for cuda_path in "${CUDA_PATHS[@]}"; do
        if [ -d "$cuda_path" ]; then
            export CUDA_HOME="$cuda_path"
            export PATH=$CUDA_HOME/bin:$PATH
            export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
            echo "Found CUDA at: $CUDA_HOME"
            break
        fi
    done
fi

echo "CUDA_HOME: ${CUDA_HOME}"
echo "PATH: ${PATH}"

# HuggingFace token (if needed for private models)
# Uncomment and set if you need authentication
# export HF_TOKEN="your_huggingface_token_here"

# Run the embedding script
echo "Starting Document Embedding..."
python embedder.py

# Capture exit code
exit_code=$?

echo "==============================================="
echo "Job completed at: $(date)"
echo "Exit code: $exit_code"
if [ $exit_code -eq 0 ]; then
    echo "Embedding generation completed successfully!"
    echo "ChromaDB vector store should be available at: ./recop_chromadb"
else
    echo "Embedding generation failed!"
fi
echo "==============================================="

exit $exit_code