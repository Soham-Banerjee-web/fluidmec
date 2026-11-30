import numpy as np
import pytest

from fluidmec.core._validation import (
    as_float_array,
    format_output,
    validate_non_negative,
    validate_non_zero,
    validate_positive,
)

# Conversion tests


def test_scalar_conversion():
    result = as_float_array(5, "Value")

    assert isinstance(result, np.ndarray)
    assert result.ndim == 0
    assert result == 5


def test_list_conversion():
    result = as_float_array([1, 2, 3], "Value")

    np.testing.assert_allclose(result, [1, 2, 3])


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_non_finite_values(value):
    with pytest.raises(ValueError):
        as_float_array(value, "Value")


def test_non_finite_array():
    with pytest.raises(ValueError):
        as_float_array([1, 2, np.nan], "Value")


# Positive validation


def test_positive_scalar():
    assert validate_positive(5, "Value") == 5


def test_positive_array():
    np.testing.assert_allclose(
        validate_positive([1, 2, 3], "Value"),
        [1, 2, 3],
    )


@pytest.mark.parametrize("value", [0, -1, np.nan, np.inf, -np.inf])
def test_invalid_positive(value):
    with pytest.raises(ValueError):
        validate_positive(value, "Value")


# Non-negative validation


def test_non_negative_zero():
    assert validate_non_negative(0, "Value") == 0


def test_non_negative_array():
    np.testing.assert_allclose(
        validate_non_negative([0, 1, 2], "Value"),
        [0, 1, 2],
    )


@pytest.mark.parametrize("value", [-1, np.nan, np.inf, -np.inf])
def test_invalid_non_negative(value):
    with pytest.raises(ValueError):
        validate_non_negative(value, "Value")


# Non-zero validation


@pytest.mark.parametrize("value", [-5, 5])
def test_valid_non_zero(value):
    assert validate_non_zero(value, "Value") == value


@pytest.mark.parametrize("value", [0, np.nan, np.inf, -np.inf])
def test_invalid_non_zero(value):
    with pytest.raises(ValueError):
        validate_non_zero(value, "Value")


def test_non_zero_array():
    with pytest.raises(ValueError):
        validate_non_zero([1, 0, -2], "Value")


# Output formatting


def test_scalar_output():
    result = format_output(np.array(5))

    assert isinstance(result, float)
    assert result == 5.0


def test_array_output():
    result = format_output([1, 2, 3])

    assert isinstance(result, np.ndarray)

    np.testing.assert_allclose(result, [1, 2, 3])


def test_multidimensional_output():
    result = format_output([[1, 2], [3, 4]])

    assert result.shape == (2, 2)


def test_error_message():
    with pytest.raises(
        ValueError,
        match="Density must be positive",
    ):
        validate_positive(-1000, "Density")
