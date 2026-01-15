import numpy as np


def pyomo_to_np_array(pyomo_variable, sizes = [3,3], dimesions = 2):
    """
    Convert a Pyomo variable to a NumPy array.
    :param pyomo_variable: The Pyomo variable to convert.
    :param sizes: The sizes of the dimensions of the NumPy array.
    :param dimesions: The number of dimensions of the NumPy array.
    :return: A NumPy array with the same values as the Pyomo variable.
    """
    if dimesions == 1:
        return np.array([round(pyomo_variable[i].value,2) for i in range(sizes[0])])
    elif dimesions == 2:
        return np.array([[round(pyomo_variable[i,j].value,2) for j in range(sizes[1])] for i in range(sizes[0])])
    

def zero_near_zero(arr, threshold=1e-4):
    """
    Sets all values in the array between -threshold and +threshold to 0.0.

    Parameters:
    - arr (np.ndarray): Input array (1D or 2D).
    - threshold (float): Threshold around zero.

    Returns:
    - np.ndarray: Modified array with near-zero values set to 0.0.
    """
    arr = np.array(arr)  # Ensure it's a NumPy array
    mask = np.abs(arr) < threshold
    arr[mask] = 0.0
    return arr