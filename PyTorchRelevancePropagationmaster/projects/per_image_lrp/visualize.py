"""Script with plot method for visualization of relevance scores.
"""
import argparse
import matplotlib.pyplot as plt
import torch
import numpy as np
import matplotlib.cm as cm


def plot_relevance_scores(
    x: torch.tensor, r: torch.tensor, name: str, outdir: str
) -> None:
    """Plots results from layer-wise relevance propagation next to original image.

    Method currently accepts only a batch size of one.

    Args:
        x: Original image.
        r: Relevance scores for original image.
        name: Image name.
        config: Argparse namespace object.

    """
    output_dir = outdir

    max_fig_size = 20
    x = x.unsqueeze(0)
    _, _, img_height, img_width = x.shape
    max_dim = max(img_height, img_width)
    fig_height, fig_width = (
        max_fig_size * img_height / max_dim,
        max_fig_size * img_width / max_dim,
    )
    x = x.detach().cpu()
    x = x.squeeze(0)
    x = (x - x.min()) / (x.max() - x.min())

    r = r.detach().cpu()

    r_min = r.min()
    r_max = r.max()
    r = (r - r_min) / (r_max - r_min)
    # threshold = np.percentile(r, 90)
    # mask = r >= threshold
    # r = r * mask
   

    heatmap = cm.afmhot(r.numpy())[:, :, :3]
    plt.figure(figsize=(8, 8))
    plt.imshow(heatmap)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(f"C:\\Users\\fa578s\\Desktop\\XAI\\RL_ASV-develop2\\xai\\heatmaps\\{name}.png", bbox_inches="tight", pad_inches=0)  # discard alpha
    # heatmap[~mask] = 0
    # x = x.numpy()
    # overlay = x.copy()
    # overlay[mask] = 0.5 * x[mask] + 0.5 * heatmap[mask]

    # Blend the heatmap on the original image
    overlay = 0.4 * x.numpy() + 0.6 * heatmap
    overlay = overlay.clip(0, 1)

    plt.figure(figsize=(8, 8))
    plt.imshow(overlay)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(f"{outdir}/{name}.png", bbox_inches="tight", pad_inches=0)
    plt.close()

    #fig, axes = plt.subplots(nrows=1, ncols=1, figsize=(fig_width, fig_height))

    # x = x[0].squeeze().permute(1, 2, 0).detach().cpu()
    # x_min = x.min()
    # x_max = x.max()
    # x = (x - x_min) / (x_max - x_min)
    # axes[0].imshow(x)
    # axes[0].set_axis_off()

    # plt.figure()

    # r_min = r.min()
    # r_max = r.max()
    # r = (r - r_min) / (r_max - r_min)
    # threshold = np.percentile(r, 90)
    # mask = r >= threshold
    # r = r * mask
    # plt.imshow(r, cmap="afmhot")
    # plt.axis('off')

    # plt.savefig(f"{output_dir}/{name}.png", bbox_inches="tight")
    # plt.close()
