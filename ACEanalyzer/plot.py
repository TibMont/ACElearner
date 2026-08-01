import numpy as np

import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable

#Written by ChatGPT, modified
def plot_array_with_values(array, cmap='viridis', text_color='black', fmt='.2f', 
                           xtick_labels=None, ytick_labels=None, 
                           x_label=None, y_label=None, cbar_label=None,
                           cbar_label_size=16, saveloc = False, figsize=(6.0, 4.4),
                           **kwargs):
    """
    Plots a 2D array using imshow and overlays the array values on the plot.

    Parameters:
    - array (2D numpy array): The array to be plotted.
    - cmap (str): Colormap to use in imshow.
    - text_color (str or 2D array): Color of the text. Can be a single color or a matrix matching the array.
    - fmt (str): Format string for the text (e.g., '.2f' for two decimal places).
    """
    
    fig, ax = plt.subplots(figsize=figsize)
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.1)
    im = ax.imshow(array, cmap=cmap, **kwargs)

    # Show all ticks and label them with the respective list entries
    ax.set_xticks(np.arange(array.shape[1]))
    ax.set_yticks(np.arange(array.shape[0]))
    if xtick_labels == None:
        ax.set_xticklabels(np.arange(array.shape[1]))
    else:
        ax.set_xticklabels(xtick_labels)
    if ytick_labels == None:
        ax.set_yticklabels(np.arange(array.shape[0]))
    else:
        ax.set_yticklabels(ytick_labels)

    if x_label != None:
        ax.set_xlabel(x_label)
    if y_label != None:
        ax.set_ylabel(y_label)

    # Loop over data dimensions and create text annotations
    for i in range(array.shape[0]):
        for j in range(array.shape[1]):
            ax.text(j, i, format(array[i, j], fmt), ha="center", va="center", color=text_color)

    fig.tight_layout(pad=2)
    plt.subplots_adjust(right=0.83, bottom=0.0, top=1.0)
    cbar = plt.colorbar(im, cax=cax)
    cbar.set_label(cbar_label, fontsize=cbar_label_size)
    if saveloc: plt.savefig(saveloc, bbox_inches='tight')
    plt.show()