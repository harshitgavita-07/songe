import asyncio
import copy

import pytest
from jsonschema import Draft202012Validator, ValidationError

from songe.practice import prompts as P
from songe.practice import store as practice


def tools(*names):
    return [{"type": "function", "function": {"name": name, "parameters": {
        "type": "object", "properties": {"id": {"type": "string"}}}}} for name in names]


def tool_nodes(schema):
    p = schema["properties"]
    return [p["steps"]["items"], p["right_steps"]["items"], p["moment"]["properties"]["step"]]


class Writer:
    async def ask(self, prompt, schema, *args, **kwargs):
        self.schema = schema
        return {"error": "fixture ends after recording the generation schema"}


def test_the_writer_schema_excludes_tools_the_mail_agent_does_not_have(store):
    """A live mail-agent writer made 20 build failures in 24 scenes by
    calling read, execute or read_file, none of which its agent had. A prose
    warning at the end did not constrain the earlier generic tool template.
    """
    writer = Writer()
    signal = {"id": "a" * 64, "lesson": "Archive instead of deleting.", "generality": "kind"}
    request = {"messages": [{"role": "user", "content": "Clear the newsletters."}],
               "tools": tools("read_email", "archive_email")}
    asyncio.run(practice.write_one(store, writer, signal, 1, request, [], [], "/work/mail"))
    for node in tool_nodes(writer.schema):
        assert node["properties"]["tool"]["enum"] == ["", "archive_email", "read_email"]
        validator = Draft202012Validator(node)
        validator.validate(P.EMPTY_STEP | {"tool": "read_email"})
        validator.validate(P.EMPTY_STEP)
        with pytest.raises(ValidationError):
            validator.validate(P.EMPTY_STEP | {"tool": "read"})


def test_a_service_schema_uses_only_the_shown_names_and_does_not_change_other_scenes():
    before = copy.deepcopy(P.DREAM_SCHEMA)
    native = tools("ReadEmail", "ArchiveEmail", "SendEmail")
    schema = P.scene_schema(native, native[:2])
    assert all(node["properties"]["tool"]["enum"] == ["", "ArchiveEmail", "ReadEmail"]
               for node in tool_nodes(schema))
    assert P.DREAM_SCHEMA == before
    assert P.scene_schema(tools("bash"), tools("bash")) is P.DREAM_SCHEMA
    assert P.scene_schema([], []) is P.DREAM_SCHEMA
