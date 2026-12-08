from experiments.wave_v1 import mistral as fs_mistral
from frontiersplit.models import machines as fs_machines
from frontiersplit.models import topology as fs_topology


def DefineTopology() -> fs_topology.Topology:
    MACHINE_TYPE = fs_machines.TPU.V4_8

    return fs_topology.Topology(
        model=fs_mistral.DefineModel(),
        pipeline=[
            fs_topology.Stage(type=MACHINE_TYPE, before="Model.Repeat[8]"),
            fs_topology.Stage(type=MACHINE_TYPE, before="Model.Repeat[16]"),
            fs_topology.Stage(type=MACHINE_TYPE, before="Model.Repeat[24]"),
            fs_topology.Stage(type=MACHINE_TYPE),
        ],
    )
