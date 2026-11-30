def test_core_imports():
    import captum, gradio, sklearn, timm, torch, transformers  # noqa: F401

    assert torch.tensor([1.0]).sum().item() == 1.0
