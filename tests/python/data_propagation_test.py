# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest
from shape_inference_test_utils import TestShapeInferenceHelper

import onnx.parser
from onnx import TensorProto
from onnx.helper import make_node, make_tensor, make_tensor_value_info


class TestDataPropagation(TestShapeInferenceHelper):
    def test_expand_symbolic_input(self) -> None:
        graph = self._make_graph(
            [("x", TensorProto.INT32, (3, 1, 2)), ("y", TensorProto.INT32, (1, 4, 2))],
            [
                make_node("Shape", ["y"], ["shape"]),
                make_node("Expand", ["x", "shape"], ["z"]),
            ],
            [],
        )
        self._assert_inferred(
            graph,
            [
                make_tensor_value_info("shape", TensorProto.INT64, (3,)),
                make_tensor_value_info("z", TensorProto.INT32, (3, 4, 2)),
            ],
            data_prop=True,
        )

    def test_constantofshape_with_symbolic_shape(self) -> None:
        graph = self._make_graph(
            [("x", TensorProto.FLOAT, (3, 4, 5))],
            [
                make_node("Shape", ["x"], ["shape"]),
                make_node(
                    "ConstantOfShape",
                    ["shape"],
                    ["y"],
                    value=make_tensor("value", TensorProto.INT32, (1,), (2,)),
                ),
            ],
            [],
        )
        self._assert_inferred(
            graph,
            [
                make_tensor_value_info("shape", TensorProto.INT64, (3,)),
                make_tensor_value_info("y", TensorProto.INT32, (3, 4, 5)),
            ],
            data_prop=True,
        )

    def test_excessive_input_length_is_not_materialized(self) -> None:
        graph = self._make_graph(
            [("x", TensorProto.FLOAT, (2**31,))],
            [make_node("Cast", ["x"], ["y"], to=TensorProto.INT64)],
            [],
        )
        self._assert_inferred(
            graph,
            [make_tensor_value_info("y", TensorProto.INT64, (2**31,))],
            data_prop=True,
        )

    def test_model_data_propagation(self) -> None:
        """Infer the shape of z by propagating the value of xshape."""
        model = onnx.parser.parse_model(
            """
            <ir_version: 7, opset_import: [ "" : 18]>
            agraph (float[4, 1, 16] x, float[1, 8, 16] y) => () {
                xshape = Shape (x)
                z = Expand (y, xshape)
            }
        """
        )
        self._assert_inferred(
            model,
            [
                make_tensor_value_info("xshape", TensorProto.INT64, (3,)),
                make_tensor_value_info("z", TensorProto.FLOAT, (4, 8, 16)),
            ],
            data_prop=True,
        )

    def test_data_prop_via_function(self) -> None:
        """Test value-propagation through function calls.
        Underlying core example is same as previous test_model_data_propagation.
        """
        model = onnx.parser.parse_model(
            """
            <ir_version: 7, opset_import: [ "" : 18, "local" : 1 ]>
            agraph (float[4, 1, 16] x, float[1, 8, 16] y) => () {
                xshape = local.GetShape (x)
                z = Expand (y, xshape)
            }
            <domain: "local", opset_import: [ "" : 18 ]>
            GetShape (x) => (shapeval) {
                shapeval = Shape(x)
            }
        """
        )
        self._assert_inferred(
            model,
            [
                make_tensor_value_info("xshape", TensorProto.INT64, (3,)),
                make_tensor_value_info("z", TensorProto.FLOAT, (4, 8, 16)),
            ],
            data_prop=True,
        )

    def test_multiple_calls_to_function(self) -> None:
        """Test value-propagation handles multiple calls to same function correctly.
        Underlying core example is same as previous test_model_data_propagation.
        """
        model = onnx.parser.parse_model(
            """
            <ir_version: 7, opset_import: [ "" : 18, "local" : 1 ]>
            agraph (float[4, 1, 16] x, float[1, 8, 16] y) => () {
                yshape = local.GetShape (y)
                xshape = local.GetShape (x)
                z = Expand (y, xshape)
                w = Expand (y, yshape)
            }
            <domain: "local", opset_import: [ "" : 18 ]>
            GetShape (x) => (shapeval) {
                shapeval = Shape(x)
            }
        """
        )
        self._assert_inferred(
            model,
            [
                make_tensor_value_info("yshape", TensorProto.INT64, (3,)),
                make_tensor_value_info("xshape", TensorProto.INT64, (3,)),
                make_tensor_value_info("z", TensorProto.FLOAT, (4, 8, 16)),
                make_tensor_value_info("w", TensorProto.FLOAT, (1, 8, 16)),
            ],
            data_prop=True,
        )

    def test_shape_arithmetic(self) -> None:
        graph = self._make_graph(
            [("x", TensorProto.FLOAT, (3, 4, 5)), ("y", TensorProto.FLOAT, (1, 2, 3))],
            [
                make_node("Shape", ["x"], ["xshape"]),
                make_node("Shape", ["y"], ["yshape"]),
                make_node("Add", ["xshape", "yshape"], ["zshape"]),
                make_node(
                    "ConstantOfShape",
                    ["zshape"],
                    ["z"],
                    value=make_tensor("value", TensorProto.INT32, (1,), (2,)),
                ),
            ],
            [],
        )
        self._assert_inferred(
            graph,
            [
                make_tensor_value_info("xshape", TensorProto.INT64, (3,)),
                make_tensor_value_info("yshape", TensorProto.INT64, (3,)),
                make_tensor_value_info("zshape", TensorProto.INT64, (3,)),
                make_tensor_value_info("z", TensorProto.INT32, (4, 6, 8)),
            ],
            data_prop=True,
        )

    def test_shape_arithmetic_with_broadcast(self) -> None:
        graph = self._make_graph(
            [("x", TensorProto.FLOAT, (3, 4, 5)), ("y", TensorProto.FLOAT, (3,))],
            [
                make_node("Shape", ["x"], ["xshape"]),
                make_node("Shape", ["y"], ["yshape"]),
                make_node("Add", ["xshape", "yshape"], ["zshape"]),
                make_node(
                    "ConstantOfShape",
                    ["zshape"],
                    ["z"],
                    value=make_tensor("value", TensorProto.INT32, (1,), (2,)),
                ),
            ],
            [],
        )
        self._assert_inferred(
            graph,
            [
                make_tensor_value_info("xshape", TensorProto.INT64, (3,)),
                make_tensor_value_info("yshape", TensorProto.INT64, (1,)),
                make_tensor_value_info("zshape", TensorProto.INT64, (3,)),
                make_tensor_value_info("z", TensorProto.INT32, (6, 7, 8)),
            ],
            data_prop=True,
        )

    def test_shape_arithmetic_with_zero_broadcast(self) -> None:
        graph = self._make_graph(
            [("x", TensorProto.FLOAT, ()), ("y", TensorProto.FLOAT, (3,))],
            [
                make_node("Shape", ["x"], ["xshape"]),
                make_node("Shape", ["y"], ["yshape"]),
                make_node("Add", ["xshape", "yshape"], ["zshape"]),
                make_node(
                    "ConstantOfShape",
                    ["zshape"],
                    ["z"],
                    value=make_tensor("value", TensorProto.INT32, (1,), (2,)),
                ),
            ],
            [],
        )
        self._assert_inferred(
            graph,
            [
                make_tensor_value_info("xshape", TensorProto.INT64, (0,)),
                make_tensor_value_info("yshape", TensorProto.INT64, (1,)),
                make_tensor_value_info("zshape", TensorProto.INT64, (0,)),
                make_tensor_value_info("z", TensorProto.INT32, ()),
            ],
            data_prop=True,
        )

    def test_add_overflow(self) -> None:
        # Add with INT64_MAX + 1 must raise InferenceError rather than silently wrapping.
        # Uses Shape to inject INT64_MAX as a known int64 value, then adds 1 via Shape.
        INT64_MAX = (1 << 63) - 1
        graph = self._make_graph(
            [
                ("x", TensorProto.FLOAT, (INT64_MAX,)),
                ("y", TensorProto.FLOAT, (1,)),
            ],
            [
                make_node("Shape", ["x"], ["xshape"]),
                make_node("Shape", ["y"], ["yshape"]),
                make_node("Add", ["xshape", "yshape"], ["zshape"]),
                make_node(
                    "ConstantOfShape",
                    ["zshape"],
                    ["z"],
                    value=make_tensor("value", TensorProto.INT32, (1,), (0,)),
                ),
            ],
            [],
        )
        with pytest.raises(onnx.shape_inference.InferenceError):
            self._assert_inferred(graph, [], data_prop=True)

    def test_sub_overflow(self) -> None:
        # Sub with INT64_MIN - 1 must raise InferenceError rather than silently wrapping.
        # Uses Constant nodes to inject the boundary values directly.
        INT64_MIN = -(1 << 63)
        graph = self._make_graph(
            [],
            [
                make_node(
                    "Constant",
                    [],
                    ["a"],
                    value=make_tensor("a", TensorProto.INT64, (1,), [INT64_MIN]),
                ),
                make_node(
                    "Constant",
                    [],
                    ["b"],
                    value=make_tensor("b", TensorProto.INT64, (1,), [1]),
                ),
                make_node("Sub", ["a", "b"], ["zshape"]),
                make_node(
                    "ConstantOfShape",
                    ["zshape"],
                    ["z"],
                    value=make_tensor("value", TensorProto.INT32, (1,), (0,)),
                ),
            ],
            [],
        )
        with pytest.raises(onnx.shape_inference.InferenceError):
            self._assert_inferred(graph, [], data_prop=True)

    def test_mul_overflow(self) -> None:
        # Mul with INT64_MAX * 2 must raise InferenceError rather than silently wrapping.
        INT64_MAX = (1 << 63) - 1
        graph = self._make_graph(
            [],
            [
                make_node(
                    "Constant",
                    [],
                    ["a"],
                    value=make_tensor("a", TensorProto.INT64, (1,), [INT64_MAX]),
                ),
                make_node(
                    "Constant",
                    [],
                    ["b"],
                    value=make_tensor("b", TensorProto.INT64, (1,), [2]),
                ),
                make_node("Mul", ["a", "b"], ["zshape"]),
                make_node(
                    "ConstantOfShape",
                    ["zshape"],
                    ["z"],
                    value=make_tensor("value", TensorProto.INT32, (1,), (0,)),
                ),
            ],
            [],
        )
        with pytest.raises(onnx.shape_inference.InferenceError):
            self._assert_inferred(graph, [], data_prop=True)

    @pytest.mark.parametrize(
        ("start", "end", "step", "expected"),
        [
            (0, 3, 2, (2, 4)),
            (2, -4, -1, (4, 3, 2)),
            (2, -4, -2, (4, 2)),
            # Steps whose magnitude exceeds the input must select only the first
            # element, without truncating to a 32-bit index.
            (2, 0, -4294967196, (4,)),
            (0, 3, 4294967295, (2,)),
            (0, 3, 4294967296, (2,)),
            (0, 3, (1 << 63) - 1, (2,)),
            (2, -4, -(1 << 63), (4,)),
        ],
    )
    def test_slice_step(
        self, start: int, end: int, step: int, expected: tuple[int, ...]
    ) -> None:
        graph = self._make_graph(
            [
                ("x", TensorProto.FLOAT, (2, 3, 4)),
                ("starts", TensorProto.INT64, (1,)),
                ("ends", TensorProto.INT64, (1,)),
                ("axes", TensorProto.INT64, (1,)),
                ("steps", TensorProto.INT64, (1,)),
            ],
            [
                make_node("Shape", ["x"], ["shape"]),
                make_node("Slice", ["shape", "starts", "ends", "axes", "steps"], ["y"]),
                make_node(
                    "ConstantOfShape",
                    ["y"],
                    ["z"],
                    value=make_tensor("value", TensorProto.INT32, (1,), (0,)),
                ),
            ],
            [],
            initializer=[
                make_tensor("starts", TensorProto.INT64, (1,), (start,)),
                make_tensor("ends", TensorProto.INT64, (1,), (end,)),
                make_tensor("axes", TensorProto.INT64, (1,), (0,)),
                make_tensor("steps", TensorProto.INT64, (1,), (step,)),
            ],
        )
        self._assert_inferred(
            graph,
            [
                make_tensor_value_info("shape", TensorProto.INT64, (3,)),
                make_tensor_value_info("y", TensorProto.INT64, (len(expected),)),
                make_tensor_value_info("z", TensorProto.INT32, expected),
            ],
            data_prop=True,
        )

    def test_empty_tensor(self) -> None:
        """Test that a Concat with an empty tensor as input is handled correctly by data-propagation."""
        model = onnx.parser.parse_model(
            """
            <ir_version: 7, opset_import: [ "" : 17]>
            agraph (float[256] y) => (float[N] z)
            <float[0] x = {}>
            {
                z = Concat <axis=0> (x, y)
            }
        """
        )
        inferred_model = onnx.shape_inference.infer_shapes(model, True, True, True)
        output = inferred_model.graph.output[0]
        assert output.type.tensor_type.shape.dim[0].dim_value == 256

    def test_empty_tensor_negative_axis(self) -> None:
        """Test that a Concat with an empty tensor as input is handled correctly by data-propagation.
        This time with a negative axis.
        """
        model = onnx.parser.parse_model(
            """
            <ir_version: 7, opset_import: [ "" : 17]>
            agraph (float[256] y) => (float[N] z)
            <float[0] x = {}>
            {
                z = Concat <axis=-1> (x, y)
            }
        """
        )
        inferred_model = onnx.shape_inference.infer_shapes(model, True, True, True)
        output = inferred_model.graph.output[0]
        assert output.type.tensor_type.shape.dim[0].dim_value == 256

    @staticmethod
    def _dims(graph: onnx.GraphProto, name: str) -> list[int | str]:
        """Returns the inferred dimensions of a value defined in the given graph."""
        value = next(v for v in [*graph.value_info, *graph.output] if v.name == name)
        return [
            dim.dim_value if dim.HasField("dim_value") else dim.dim_param
            for dim in value.type.tensor_type.shape.dim
        ]

    def test_sibling_subgraphs_reuse_names(self) -> None:
        """The value of "shape" in one branch must not be used in the other one."""
        model = onnx.parser.parse_model(
            """
            <ir_version: 9, opset_import: [ "" : 18]>
            agraph (bool c, float[2, 3] x, float[3, 4] y) => (float[A, B] z)
            {
                z = If (c) <
                    then_branch = then_graph () => (float[C, D] then_out) {
                        shape = Shape (x)
                        then_out = ConstantOfShape (shape)
                    },
                    else_branch = else_graph () => (float[E, F] else_out) {
                        shape = Shape (y)
                        else_out = ConstantOfShape (shape)
                    }
                >
            }
            """
        )
        inferred = onnx.shape_inference.infer_shapes(model, True, True, True)
        else_graph, then_graph = sorted(
            (attr.g for attr in inferred.graph.node[0].attribute),
            key=lambda graph: graph.name,
        )
        assert self._dims(then_graph, "then_out") == [2, 3]
        assert self._dims(else_graph, "else_out") == [3, 4]
        assert self._dims(inferred.graph, "z") == ["A", "B"]

    def test_unknown_value_in_sibling_subgraph(self) -> None:
        """An unknown value stays unknown if the other branch knows a value of that name."""
        model = onnx.parser.parse_model(
            """
            <ir_version: 9, opset_import: [ "" : 18]>
            agraph (bool c, float[6] x, float[2, 3] y, int64[2] dynamic) => (float[A, B] z)
            {
                z = If (c) <
                    then_branch = then_graph () => (float[C, D] then_out) {
                        shape = Shape (y)
                        then_out = Reshape (x, shape)
                    },
                    else_branch = else_graph () => (float[E, F] else_out) {
                        shape = Abs (dynamic)
                        else_out = Reshape (x, shape)
                    }
                >
            }
            """
        )
        inferred = onnx.shape_inference.infer_shapes(model, True, True, True)
        else_graph, then_graph = sorted(
            (attr.g for attr in inferred.graph.node[0].attribute),
            key=lambda graph: graph.name,
        )
        assert self._dims(then_graph, "then_out") == [2, 3]
        assert self._dims(else_graph, "else_out") == ["E", "F"]
        assert self._dims(inferred.graph, "z") == ["A", "B"]

    def test_name_reused_after_subgraph(self) -> None:
        """A name of a subgraph is free again in the nodes that follow it."""
        model = onnx.parser.parse_model(
            """
            <ir_version: 9, opset_import: [ "" : 18]>
            agraph (bool c, float[2, 3] x) => (float[A, B] y, float[C] z)
            {
                y = If (c) <
                    then_branch = then_graph () => (float[D, E] then_out) {
                        shape = Shape (x)
                        then_out = ConstantOfShape (shape)
                    },
                    else_branch = else_graph () => (float[F, G] else_out) {
                        else_out = Identity (x)
                    }
                >
                shape = Shape <start = 1> (x)
                result = ConstantOfShape (shape)
                z = Identity (result)
            }
            """
        )
        inferred = onnx.shape_inference.infer_shapes(model, True, True, True)
        assert self._dims(inferred.graph, "result") == [3]

    def test_value_propagated_into_subgraph(self) -> None:
        model = onnx.parser.parse_model(
            """
            <ir_version: 9, opset_import: [ "" : 18]>
            agraph (bool c, float[2, N] x) => (y)
            {
                shape = Shape (x)
                y = If (c) <
                    then_branch = then_graph () => (then_out) {
                        then_out = ConstantOfShape (shape)
                    },
                    else_branch = else_graph () => (else_out) {
                        else_out = Identity (x)
                    }
                >
            }
            """
        )
        inferred = onnx.shape_inference.infer_shapes(model, True, True, True)
        assert self._dims(inferred.graph, "y") == [2, "N"]
