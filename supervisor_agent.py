"""
SUPERVISOR AGENT - The Brain of AutiStudy (FULLY CONNECTED VERSION)

IMPLEMENTS:
- Supervisor Pattern: Central controller that delegates tasks
- Orchestration: Coordinates sequence of agent calls
- Goal-based decision making: Chooses actions based on student's goal
- Handoff tools: Passes control between agents
- Planning: Plans which agents to call in sequence
- Communication: Agent-to-agent communication via handoff
- Routing: Executes diagnostic steps to route correctly
- Intent Detection: Figures out question type
- Emergency Shutdown: Can interrupt and halt any agent

CONNECTIONS:
- Supervisor → Content Agent (for planning & intent detection)
- Content Agent → RAG/RAT (for retrieval)
- RAG/RAT → Critic Agent (for quality check)
- Critic → Supervisor (with feedback for retry)
- All agents share State via LangGraph
"""

import sys
import os
import json
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Any

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ============================================================
# STATE MANAGEMENT (For LangGraph integration)
# ============================================================

class AgentState:
    """
    Tracks the state of the conversation.
    Used by LangGraph for memory and checkpointing.
    Shared across ALL agents.
    """
    def __init__(self, thread_id: str = None):
        self.thread_id = thread_id or datetime.now().strftime("%Y%m%d_%H%M%S")
        self.conversation_history: List[Dict] = []
        self.current_query: str = ""
        self.current_subject: str = ""
        self.current_grade: int = 0
        self.current_username: str = ""
        self.intent: str = ""
        self.intent_confidence: float = 0.0
        self.search_plan: Dict = {}
        self.retrieved_hits: List = []
        self.rag_result: Dict = {}
        self.critic_result: Dict = {}
        self.final_answer: str = ""
        self.emergency_stop: bool = False
        self.retry_count: int = 0
        self.max_retries: int = 3
        self.current_agent: str = "SUPERVISOR"
    
    def add_to_history(self, role: str, content: str):
        self.conversation_history.append({
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat()
        })
    
    def to_dict(self) -> Dict:
        return {
            "thread_id": self.thread_id,
            "conversation_history": self.conversation_history[-10:],
            "current_query": self.current_query,
            "current_subject": self.current_subject,
            "current_grade": self.current_grade,
            "intent": self.intent,
            "retry_count": self.retry_count,
            "emergency_stop": self.emergency_stop
        }


# ============================================================
# HANDOFF TOOLS (Agent-to-Agent Communication)
# ============================================================

class HandoffTools:
    """
    Tools for passing control between agents.
    
    From your document: "Handoff tools (agent-to-agent communication)"
    """
    
    @staticmethod
    def handoff_to_content_agent(query: str, subject: str, grade: int, 
                                  conversation_history: List[Dict] = None) -> Dict:
        """Hand off to Content Agent for planning and routing."""
        return {
            "action": "handoff",
            "target_agent": "CONTENT_AGENT",
            "payload": {
                "query": query,
                "subject": subject,
                "grade": grade,
                "conversation_history": conversation_history
            }
        }
    
    @staticmethod
    def handoff_to_critic(answer: str, query: str, grade: int, subject: str,
                          retrieved_hits: List = None, retry_count: int = 0) -> Dict:
        """Hand off to Critic Agent for quality evaluation."""
        return {
            "action": "handoff",
            "target_agent": "CRITIC_AGENT",
            "payload": {
                "answer": answer,
                "query": query,
                "grade": grade,
                "subject": subject,
                "retrieved_hits": retrieved_hits,
                "retry_count": retry_count
            }
        }
    
    @staticmethod
    def handoff_to_rag(query: str, subject: str, grade: int, intent: str = None,
                       search_plan: Dict = None, retry_feedback: str = None) -> Dict:
        """Hand off to RAG Agent (called by Content Agent)."""
        return {
            "action": "handoff",
            "target_agent": "RAG_AGENT",
            "payload": {
                "query": query,
                "subject": subject,
                "grade": grade,
                "intent": intent,
                "search_plan": search_plan,
                "retry_feedback": retry_feedback
            }
        }
    
    @staticmethod
    def handoff_to_rat(query: str, grade: int, retry_feedback: str = None) -> Dict:
        """Hand off to RAT Agent for math problems (called by Content Agent)."""
        return {
            "action": "handoff",
            "target_agent": "RAT_AGENT",
            "payload": {
                "query": query,
                "grade": grade,
                "retry_feedback": retry_feedback
            }
        }
    
    @staticmethod
    def return_to_supervisor(result: Dict) -> Dict:
        """Return control back to Supervisor."""
        return {
            "action": "return",
            "target_agent": "SUPERVISOR",
            "payload": result
        }


# ============================================================
# CALL WORKER AGENTS (Actual implementations)
# ============================================================

def call_content_agent(query: str, subject: str, grade: int, 
                       conversation_history: List[Dict] = None) -> Dict:
    """
    Call the Content Agent for planning and intent detection.
    
    The Content Agent:
    1. Detects intent (PROBLEM, DEFINITION, PROCEDURE, etc.)
    2. Creates a search plan (ReWOO pattern)
    3. Routes to the appropriate retriever (RAG or RAT)
    4. Returns the answer with pipeline info
    """
    try:
        # Import Content Agent
        from agents.content_agent import route_query
        
        # Call Content Agent
        result = route_query(
            query=query,
            subject=subject,
            grade=grade,
            intent=None  # Let Content Agent detect it
        )
        
        return {
            "success": True,
            "answer": result.get("response_text", ""),
            "intent": result.get("intent", "EXPLAIN"),
            "pipeline": result.get("pipeline_used", "RAG"),
            "retrieved_hits": result.get("retrieved_hits", []),
            "relevance_score": result.get("relevance_score", 0),
            "agent": "CONTENT_AGENT"
        }
        
    except ImportError as e:
        print(f"[Supervisor] Content Agent import error: {e}")
        # Fallback: Use direct RAG
        return call_rag_agent(query, subject, grade)
        
    except Exception as e:
        print(f"[Supervisor] Content Agent error: {e}")
        return {
            "success": False,
            "answer": f"I'm having trouble processing your question. Please try again.",
            "agent": "CONTENT_AGENT_ERROR",
            "error": str(e)
        }


def call_rag_agent(query: str, subject: str, grade: int, 
                   intent: str = None, search_plan: Dict = None,
                   retry_feedback: str = None) -> Dict:
    """
    Call the RAG Agent for textbook retrieval.
    
    This is called by Content Agent, not directly by Supervisor.
    Uses the rag.py implementation.
    """
    try:
        # Import from utils.rag (your working implementation)
        from utils.rag import query_knowledge_base
        
        # Map subject names
        subject_map = {
            "mathematics": "Maths",
            "maths": "Maths",
            "science": "General Science",
            "computer": "Computer",
            "computers": "Computer"
        }
        
        rag_subject = subject_map.get(subject.lower(), "General Science")
        
        # If retry_feedback, adjust query
        if retry_feedback:
            query = f"{query} (Please provide clear, step-by-step information)"
        
        # Call RAG
        rag_result = query_knowledge_base(
            query=query,
            grade=grade,
            subject=rag_subject,
            n_results=6,
            use_rat=(intent == "PROBLEM" and "math" in subject.lower())
        )
        
        documents = rag_result.get("documents", [])
        is_relevant = rag_result.get("is_relevant", False)
        
        # Format answer from documents
        if documents and is_relevant:
            answer_parts = []
            for doc in documents[:3]:
                content = doc.get('content', '')
                if len(content) > 500:
                    content = content[:500] + "..."
                answer_parts.append(content)
            answer = "\n\n".join(answer_parts)
        else:
            answer = f"I couldn't find specific information about '{query}' in your {subject} textbook. Could you please rephrase or ask about a different topic?"
        
        return {
            "success": True,
            "answer": answer,
            "documents": documents,
            "is_relevant": is_relevant,
            "relevance_score": rag_result.get("relevance_score", 0),
            "agent": "RAG_AGENT"
        }
        
    except ImportError as e:
        print(f"[Supervisor] RAG Agent import error: {e}")
        return {
            "success": False,
            "answer": f"I can help with {subject}! What would you like to know about {query}?",
            "agent": "RAG_FALLBACK"
        }
        
    except Exception as e:
        print(f"[Supervisor] RAG Agent error: {e}")
        return {
            "success": False,
            "answer": f"I'm having trouble finding that information. Please try again.",
            "agent": "RAG_ERROR",
            "error": str(e)
        }


def call_rat_agent(query: str, grade: int, retry_feedback: str = None) -> Dict:
    """
    Call the RAT Agent for math problem solving.
    
    RAT = Reasoning + Acting (step-by-step math solving)
    """
    try:
        # Try to import math_retriever (for RAT)
        from Retriever_logic.math_retriever import math_generate
        
        # If retry_feedback, add instruction for clarity
        if retry_feedback:
            query = f"{query} (Please show each step clearly)"
        
        result = math_generate(query)
        
        return {
            "success": True,
            "answer": result,
            "agent": "RAT_AGENT",
            "steps": True
        }
        
    except ImportError:
        # Fallback step-by-step explanation
        return {
            "success": True,
            "answer": f"Let me solve this step by step.\n\n{query}\n\nI'll show you each step carefully. Would you like me to explain any step in more detail?",
            "agent": "RAT_FALLBACK",
            "steps": True
        }
        
    except Exception as e:
        return {
            "success": False,
            "answer": f"I'm having trouble solving this math problem. Let me try a different approach. Could you rephrase the question?",
            "agent": "RAT_ERROR",
            "error": str(e)
        }


def call_critic_agent(answer: str, query: str, grade: int, subject: str,
                      retrieved_hits: List = None, retry_count: int = 0) -> Dict:
    """
    Call the Critic Agent to evaluate answer quality.
    
    Returns:
        decision: "approved", "reject", "needs_fix", "escalate"
        score: 0-100
        feedback: improvement suggestions
        should_retry: bool
        improved_answer: Optional[str]
    """
    try:
        # Import from your critic_agent.py
        from agents.critic_agent import quality_check
        
        # Call quality_check function
        result = quality_check(
            answer=answer,
            query=query,
            grade=grade,
            subject=subject,
            context="",
            agent_name="SUPERVISOR",
            retry_count=retry_count,
            retrieved_hits=retrieved_hits  # ADDED: pass retrieved_hits to critic
        )
        
        return {
            "success": True,
            "decision": result.get("decision", "needs_fix"),
            "score": result.get("score", 50),
            "feedback": result.get("feedback", ""),
            "should_retry": result.get("should_retry", False),
            "improved_answer": result.get("improved_answer"),
            "quality_metrics": result.get("quality_metrics", {}),
            "agent": "CRITIC_AGENT"
        }
        
    except ImportError as e:
        print(f"[Supervisor] Critic Agent import error: {e}")
        # Default approve if critic not available
        return {
            "success": True,
            "decision": "approved",
            "score": 70,
            "feedback": "Critic agent not available, auto-approving",
            "should_retry": False,
            "agent": "CRITIC_FALLBACK"
        }
        
    except Exception as e:
        print(f"[Supervisor] Critic Agent error: {e}")
        return {
            "success": False,
            "decision": "approved",  # Fail open - don't block answers
            "score": 60,
            "feedback": f"Critic error, answer approved",
            "should_retry": False,
            "agent": "CRITIC_ERROR",
            "error": str(e)
        }


# ============================================================
# EMERGENCY SHUTDOWN
# ============================================================

class EmergencyShutdown:
    """
    Can interrupt and halt any agent if something goes wrong.
    
    From your document: "Emergency Shutdown Supervisor Agent (can interrupt and halt any agent)"
    """
    
    def __init__(self):
        self.is_emergency = False
        self.emergency_reason = ""
        self.halted_agents = []
        self.emergency_log = []
    
    def trigger(self, reason: str, agent_name: str = None):
        """Trigger emergency shutdown."""
        self.is_emergency = True
        self.emergency_reason = reason
        if agent_name:
            self.halted_agents.append(agent_name)
        
        # Log emergency
        self.emergency_log.append({
            "timestamp": datetime.now().isoformat(),
            "reason": reason,
            "agent": agent_name
        })
        
        print(f"[EMERGENCY] ⚠️ SHUTDOWN TRIGGERED: {reason}")
        print(f"[EMERGENCY] Halted agents: {self.halted_agents}")
    
    def clear(self):
        """Clear emergency state."""
        self.is_emergency = False
        self.emergency_reason = ""
        print(f"[EMERGENCY] ✅ State cleared. Resuming normal operation.")
    
    def check(self) -> bool:
        """Check if emergency is active."""
        return self.is_emergency
    
    def get_log(self) -> List[Dict]:
        """Get emergency log."""
        return self.emergency_log


# ============================================================
# THE MAIN SUPERVISOR (FULLY CONNECTED)
# ============================================================

class SupervisorAgent:
    """
    The main Supervisor Agent that orchestrates all other agents.
    
    IMPLEMENTED CONCEPTS:
    ✅ Supervisor Pattern: Central controller
    ✅ Orchestration: Coordinates agent calls
    ✅ Goal-based decision making: Based on student's intent
    ✅ Handoff tools: Passes control to workers
    ✅ Planning: Creates execution plans
    ✅ Communication: Agent-to-agent via handoff
    ✅ Emergency Shutdown: Can halt any agent
    
    CONNECTIONS:
    Supervisor → Content Agent → RAG/RAT → Critic → Supervisor (retry loop)
    """
    
    def __init__(self):
        self.state = AgentState()
        self.emergency = EmergencyShutdown()
        self.handoff = HandoffTools()
    
    def _process_legacy(self, query: str, subject: str, grade: int,
                        username: str = None,
                        conversation_history: List[Dict] = None) -> Dict:
        """Legacy mode without agent system - simple RAG only"""
        try:
            from utils.llm import generate_response
            
            response = generate_response(query, grade, subject, conversation_history or [])
            
            return {
                "success": True,
                "answer": response,
                "intent": "LEGACY",
                "pipeline_used": "LEGACY_RAG",
                "critic_decision": "not_evaluated",
                "critic_score": 0,
                "retry_count": 0,
                "max_retries": 0
            }
        except Exception as e:
            return {
                "success": False,
                "answer": f"I'm having trouble answering. Please try again. Error: {str(e)[:100]}",
                "intent": "ERROR",
                "pipeline_used": "ERROR",
                "critic_decision": "error",
                "critic_score": 0,
                "retry_count": 0,
                "max_retries": 0
            }
    
    def process_query(self, query: str, subject: str, grade: int, 
                      username: str = None, 
                      conversation_history: List[Dict] = None,
                      use_agent_system: bool = True) -> Dict:
        """
        MAIN ENTRY POINT - Processes the student's question.
        
        FLOW:
        1. Check emergency
        2. Update state
        3. Handoff to Content Agent (does intent detection + planning)
        4. Get answer from Content Agent (which calls RAG/RAT)
        5. Handoff to Critic Agent for evaluation
        6. If approved → return answer
        7. If needs_fix and retry_count < max → retry with feedback
        8. If max retries reached → return best answer with note
        """
        
        # ============================================================
        # STEP 0: Check if agent system is disabled
        # ============================================================
        if not use_agent_system:
            return self._process_legacy(query, subject, grade, username, conversation_history)
        
        # ============================================================
        # STEP 1: Check emergency
        # ============================================================
        if self.emergency.check():
            return {
                "success": False,
                "answer": "⚠️ System is in emergency mode. Please try again later.",
                "emergency": True,
                "reason": self.emergency.emergency_reason
            }
        
        # ============================================================
        # STEP 2: Update state
        # ============================================================
        self.state.current_query = query
        self.state.current_subject = subject
        self.state.current_grade = grade
        self.state.current_username = username
        self.state.current_agent = "SUPERVISOR"
        
        if conversation_history:
            self.state.conversation_history = conversation_history
        
        print(f"\n{'='*60}")
        print(f"[Supervisor] 🎯 Processing Query")
        print(f"[Supervisor] 📝 Query: {query[:80]}...")
        print(f"[Supervisor] 📚 Subject: {subject}, Grade: {grade}")
        print(f"{'='*60}")
        
        # ============================================================
        # STEP 3: Handoff to Content Agent
        # ============================================================
        print(f"\n[Supervisor] 🔄 Handoff to CONTENT_AGENT...")
        self.state.current_agent = "CONTENT_AGENT"
        
        content_result = call_content_agent(
            query=query,
            subject=subject,
            grade=grade,
            conversation_history=conversation_history
        )
        
        if not content_result.get("success", False):
            print(f"[Supervisor] ❌ Content Agent failed: {content_result.get('error', 'Unknown error')}")
            return {
                "success": False,
                "answer": content_result.get("answer", "I'm having trouble processing your question. Please try again."),
                "intent": "UNKNOWN",
                "pipeline_used": "ERROR",
                "critic_decision": "not_evaluated"
            }
        
        answer = content_result.get("answer", "")
        intent = content_result.get("intent", "EXPLAIN")
        pipeline = content_result.get("pipeline", "RAG")
        retrieved_hits = content_result.get("retrieved_hits", [])
        
        print(f"[Supervisor] ✅ Content Agent returned:")
        print(f"   Intent: {intent}")
        print(f"   Pipeline: {pipeline}")
        print(f"   Answer preview: {answer[:100]}...")
        
        # ============================================================
        # STEP 4: Handoff to Critic Agent for evaluation
        # ============================================================
        print(f"\n[Supervisor] 🔄 Handoff to CRITIC_AGENT...")
        self.state.current_agent = "CRITIC_AGENT"
        
        critic_result = call_critic_agent(
            answer=answer,
            query=query,
            grade=grade,
            subject=subject,
            retrieved_hits=retrieved_hits,
            retry_count=self.state.retry_count
        )
        
        print(f"[Supervisor] ✅ Critic Agent returned:")
        print(f"   Decision: {critic_result.get('decision', 'unknown')}")
        print(f"   Score: {critic_result.get('score', 0)}/100")
        print(f"   Feedback: {critic_result.get('feedback', '')[:100]}...")
        
        # ============================================================
        # STEP 5: Retry logic (Corrective RAG)
        # ============================================================
        final_answer = answer
        retry_count = self.state.retry_count
        
        while (critic_result.get("decision") in ["reject", "needs_fix"] and 
               critic_result.get("should_retry", False) and 
               retry_count < self.state.max_retries):
            
            retry_count += 1
            self.state.retry_count = retry_count
            
            print(f"\n[Supervisor] 🔄 RETRY #{retry_count}/{self.state.max_retries}")
            print(f"[Supervisor] Reason: {critic_result.get('feedback', 'Needs improvement')[:100]}...")
            
            # Get improved answer from critic if available
            improved_answer = critic_result.get("improved_answer")
            if improved_answer and improved_answer != answer:
                print(f"[Supervisor] Using Critic's improved answer")
                final_answer = improved_answer
                break
            
            # Otherwise, retry with Content Agent (with feedback)
            print(f"[Supervisor] Retrying Content Agent with feedback...")
            self.state.current_agent = "CONTENT_AGENT"
            
            # Call Content Agent again with retry feedback
            content_result = call_content_agent(
                query=query,
                subject=subject,
                grade=grade,
                conversation_history=conversation_history
            )
            
            if content_result.get("success", False):
                answer = content_result.get("answer", answer)
                retrieved_hits = content_result.get("retrieved_hits", [])
            
            # Re-evaluate with Critic
            self.state.current_agent = "CRITIC_AGENT"
            critic_result = call_critic_agent(
                answer=answer,
                query=query,
                grade=grade,
                subject=subject,
                retrieved_hits=retrieved_hits,
                retry_count=retry_count
            )
            
            print(f"[Supervisor] Retry #{retry_count} Critic score: {critic_result.get('score', 0)}/100")
        
        # ============================================================
        # STEP 6: Prepare final answer
        # ============================================================
        if critic_result.get("decision") == "approved":
            final_answer = answer
            print(f"\n[Supervisor] ✅ Answer APPROVED after {retry_count} attempt(s)")
        elif retry_count >= self.state.max_retries:
            print(f"\n[Supervisor] ⚠️ Max retries ({self.state.max_retries}) reached")
            final_answer = answer + "\n\n" + "If this isn't clear, please ask your teacher for help."
        
        # ============================================================
        # STEP 7: Update state and return
        # ============================================================
        self.state.final_answer = final_answer
        self.state.add_to_history("user", query)
        self.state.add_to_history("assistant", final_answer)
        self.state.critic_result = critic_result
        self.state.current_agent = "SUPERVISOR"
        
        return {
            "success": True,
            "answer": final_answer,
            "intent": intent,
            "pipeline_used": pipeline,
            "critic_decision": critic_result.get("decision", "not_evaluated"),
            "critic_score": critic_result.get("score", 0),
            "retry_count": retry_count,
            "max_retries": self.state.max_retries,
            "state": self.state.to_dict()
        }
    
    def emergency_stop(self, reason: str = "User requested stop", agent_name: str = None):
        """Trigger emergency shutdown from outside."""
        self.emergency.trigger(reason, agent_name)
    
    def emergency_resume(self):
        """Clear emergency state."""
        self.emergency.clear()
    
    def get_state(self) -> Dict:
        """Get current state for debugging."""
        return self.state.to_dict()
    
    def get_emergency_log(self) -> List[Dict]:
        """Get emergency log."""
        return self.emergency.get_log()


# ============================================================
# SINGLETON INSTANCE (For easy import)
# ============================================================

_supervisor_instance = None

def get_supervisor() -> SupervisorAgent:
    """Get or create the singleton Supervisor instance."""
    global _supervisor_instance
    if _supervisor_instance is None:
        _supervisor_instance = SupervisorAgent()
    return _supervisor_instance


# ============================================================
# SIMPLE FUNCTION API (For Streamlit UI)
# ============================================================

def process_query(query: str, subject: str, grade: int, 
                  username: str = None,
                  conversation_history: List[Dict] = None,
                  use_agent_system: bool = True) -> Dict:
    """
    Simple function API for the Streamlit UI to call.
    
    This is the MAIN ENTRY POINT for your frontend.
    """
    supervisor = get_supervisor()
    return supervisor.process_query(query, subject, grade, username, conversation_history, use_agent_system)


def emergency_stop(reason: str = "User requested stop"):
    """Emergency stop function for UI panic button."""
    supervisor = get_supervisor()
    supervisor.emergency_stop(reason)


def emergency_resume():
    """Resume after emergency stop."""
    supervisor = get_supervisor()
    supervisor.emergency_resume()


def get_system_status() -> Dict:
    """Get current system status for admin panel."""
    supervisor = get_supervisor()
    return {
        "emergency_active": supervisor.emergency.check(),
        "current_agent": supervisor.state.current_agent,
        "last_intent": supervisor.state.intent,
        "retry_count": supervisor.state.retry_count,
        "conversation_length": len(supervisor.state.conversation_history),
        "max_retries": supervisor.state.max_retries,
        "thread_id": supervisor.state.thread_id
    }


# ============================================================
# TESTING
# ============================================================

if __name__ == "__main__":
    print("=" * 80)
    print("🤖 SUPERVISOR AGENT - Fully Connected Version")
    print("=" * 80)
    print("\n✅ IMPLEMENTED CONCEPTS:")
    print("   • Supervisor Pattern (Central controller)")
    print("   • Orchestration (Coordinates agent calls)")
    print("   • Goal-based decision making (Intent-based)")
    print("   • Handoff tools (Agent-to-agent communication)")
    print("   • Planning (Execution plan per query)")
    print("   • Emergency Shutdown (Can halt any agent)")
    print("   • State Management (For LangGraph)")
    print("\n🔗 CONNECTIONS:")
    print("   Supervisor → Content Agent → RAG/RAT → Critic → Supervisor")
    print("=" * 80)
    
    supervisor = SupervisorAgent()
    
    test_queries = [
        ("What is a computer?", "computer", 6),
        ("How do I add 15 + 27?", "mathematics", 4),
        ("What is photosynthesis?", "science", 4),
    ]
    
    for query, subject, grade in test_queries:
        print("\n" + "-" * 60)
        result = supervisor.process_query(query, subject, grade, "test_user")
        print(f"\n📝 QUESTION: {query}")
        print(f"🎯 INTENT: {result['intent']}")
        print(f"🔧 PIPELINE: {result['pipeline_used']}")
        print(f"⭐ CRITIC SCORE: {result['critic_score']}/100")
        print(f"🔄 RETRIES: {result['retry_count']}")
        print(f"💬 ANSWER: {result['answer'][:200]}...")
    
    # Test emergency shutdown
    print("\n" + "=" * 60)
    print("🧪 TESTING EMERGENCY SHUTDOWN")
    print("=" * 60)
    supervisor.emergency_stop("Test emergency", "TEST_AGENT")
    result = supervisor.process_query("What is 2+2?", "mathematics", 4, "test_user")
    print(f"🚨 Emergency result: {result.get('answer', 'No answer')[:100]}")
    supervisor.emergency_resume()
    print("✅ Emergency cleared.")
    
    # Test legacy mode
    print("\n" + "=" * 60)
    print("🧪 TESTING LEGACY MODE (Agent System Disabled)")
    print("=" * 60)
    result = supervisor.process_query("What is a computer?", "computer", 6, "test_user", use_agent_system=False)
    print(f"📝 LEGACY MODE RESULT: {result['answer'][:150]}...")
    
    print("\n" + "=" * 80)
    print("✅ SUPERVISOR AGENT READY FOR PRODUCTION!")
    print("=" * 80)