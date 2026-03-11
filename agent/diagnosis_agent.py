from langchain_community.chat_models import ChatOllama
 
 
class DiagnosisAgent:
 
    def __init__(self):
 
        self.llm = ChatOllama(
            model="llama3"
        )
 
    def diagnose(self, drift_report, performance_report, root_cause):
 
        prompt = f"""
You are an ML monitoring expert.
 
Drift Report:
{drift_report}
 
Performance Report:
{performance_report}
 
Root Cause Analysis:
{root_cause}
 
Explain why the model performance degraded and suggest actions.
"""
 
        response = self.llm.invoke(prompt)
 
        return response.content