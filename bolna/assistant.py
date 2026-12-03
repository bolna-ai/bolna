from bolna.models import *
from bolna.agent_manager import AssistantManager


class Assistant:
    def __init__(self, name="trial_agent"):
        self.name = name
        self.tasks = []
        self.turn_based_conversation = False
        self.input_queue = None
        self.output_queue = None

    def add_task(
        self,
        task_type,
        llm_agent,
        input_queue=None,
        output_queue=None,
        transcriber=None,
        synthesizer=None,
        enable_textual_input=False,
    ):
        pipelines = []
        toolchain_args = {}
        tools_config_args = {}
        toolchain_args["execution"] = "parallel"
        toolchain_args["pipelines"] = pipelines
        tools_config_args["llm_agent"] = llm_agent
        tools_config_args["input"] = {"format": "wav", "provider": "default"}
        self.input_queue = input_queue
        self.output_queue = output_queue

        tools_config_args["output"] = {"format": "wav", "provider": "default"}
        if transcriber is None:
            pipelines.append(["llm"])
        else:
            tools_config_args["transcriber"] = transcriber
            pipeline = ["transcriber", "llm"]
            if synthesizer is not None:
                pipeline.append("synthesizer")
                tools_config_args["synthesizer"] = synthesizer
            pipelines.append(pipeline)

        if enable_textual_input:
            if ["llm"] not in pipelines:
                pipelines.append(["llm"])
            if transcriber is None:
                # Text-only is a whole-assistant mode, not a per-task flag: run the
                # turn-based chat path, which builds no speech legs.
                self.turn_based_conversation = True

        toolchain = ToolsChainModel(execution="parallel", pipelines=pipelines)
        task = Task(tools_config=ToolsConfig(**tools_config_args), toolchain=toolchain, task_type=task_type).dict()
        self.tasks.append(task)

    async def execute(self):
        agent_config = {"agent_name": self.name, "tasks": self.tasks}
        self.manager = AssistantManager(
            agent_config,
            ws=None,
            input_queue=self.input_queue,
            output_queue=self.output_queue,
            turn_based_conversation=self.turn_based_conversation or None,
        )
        async for index, task_output in self.manager.run(local=True):
            yield task_output
