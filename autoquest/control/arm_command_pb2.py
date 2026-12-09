"""Generated-compatible Python Protobuf module for `arm_command.proto`.

Builds the exact proto3 descriptor via `google.protobuf.descriptor_pb2` so it works
identically with standard `google.protobuf` runtimes even without `protoc` installed.
"""

from __future__ import annotations

from google.protobuf import descriptor_pb2, descriptor_pool, message_factory

_PROTO_NAME = "arm_command.proto"
_PACKAGE = "autoquest.control"

_FIELDS: tuple[tuple[str, int, int], ...] = (
    ("seq_id", 1, descriptor_pb2.FieldDescriptorProto.TYPE_UINT64),
    ("timestamp_ms", 2, descriptor_pb2.FieldDescriptorProto.TYPE_UINT64),
    ("x", 3, descriptor_pb2.FieldDescriptorProto.TYPE_FLOAT),
    ("y", 4, descriptor_pb2.FieldDescriptorProto.TYPE_FLOAT),
    ("z", 5, descriptor_pb2.FieldDescriptorProto.TYPE_FLOAT),
    ("roll", 6, descriptor_pb2.FieldDescriptorProto.TYPE_FLOAT),
    ("pitch", 7, descriptor_pb2.FieldDescriptorProto.TYPE_FLOAT),
    ("yaw", 8, descriptor_pb2.FieldDescriptorProto.TYPE_FLOAT),
    ("gripper", 9, descriptor_pb2.FieldDescriptorProto.TYPE_FLOAT),
    ("is_valid", 10, descriptor_pb2.FieldDescriptorProto.TYPE_BOOL),
)


def _get_or_register_descriptor():
    pool = descriptor_pool.Default()
    try:
        return pool.FindFileByName(_PROTO_NAME)
    except KeyError:
        file_proto = descriptor_pb2.FileDescriptorProto(
            name=_PROTO_NAME,
            package=_PACKAGE,
            syntax="proto3",
        )
        msg_proto = file_proto.message_type.add(name="ArmCommand")
        for field_name, number, field_type in _FIELDS:
            msg_proto.field.add(
                name=field_name,
                number=number,
                label=descriptor_pb2.FieldDescriptorProto.LABEL_OPTIONAL,
                type=field_type,
            )
        return pool.AddSerializedFile(file_proto.SerializeToString())


DESCRIPTOR = _get_or_register_descriptor()
ArmCommand = message_factory.GetMessageClass(DESCRIPTOR.message_types_by_name["ArmCommand"])

__all__ = ["DESCRIPTOR", "ArmCommand"]
