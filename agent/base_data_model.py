from pydantic import BaseModel, Field

class ExecutionAssistant(BaseModel):
    """
    将工作转交给【执行agent】，该助理负责执行【主agent】规划好的任务。
    """

    request: str = Field(
        description="【主agent】已经规划好的任务的步骤，【执行agent】需要根据这个步骤规划执行任务。"
    )


class ReviewAssistant(BaseModel):
    """
    将工作转交给【审查agent】，该助理负责审查问题、审查问题和回答。
    """

    request: str = Field(
        description="用户的问题或者是用户的问题和待验证的回答，【审查agent】需要根据这个信息进行审查，并给出审查结果。"
    )