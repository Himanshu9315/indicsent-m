"""Print library versions and available hardware. Run: python -m src.env_check"""
import platform

import sklearn
import timm
import torch
import transformers


def main() -> None:
    print(f"python        {platform.python_version()}")
    print(f"torch         {torch.__version__}")
    print(f"transformers  {transformers.__version__}")
    print(f"timm          {timm.__version__}")
    print(f"scikit-learn  {sklearn.__version__}")
    if torch.cuda.is_available():
        print(f"device        cuda ({torch.cuda.get_device_name(0)})")
    else:
        print("device        cpu (no CUDA GPU visible)")


if __name__ == "__main__":
    main()
