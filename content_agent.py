"""
CONTENT AGENT - The Librarian
Decides what to find and routes to the right retriever.
Called by supervisor_agent.py every time a student asks a question.

IMPLEMENTED CONCEPTS:
- Goal-Based Agent (plans ahead for specific goal)
- Intent Detection (perception component)
- Planning (ReWOO paradigm - plan upfront then execute)
- Agentic RAG (decides what to retrieve)
- Corrective RAG (retries with feedback from Critic Agent)
- Reflection Pattern (improves based on feedback)
- LLM-based Subject Detection (catches ANY question, no hardcoded keywords)
"""

import re
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import from working rag.py
from utils.rag import query_knowledge_base, format_context_for_prompt

# Import LLM for response generation
from utils.llm import generate_response

# Import Critic Agent for quality checking
from agents.critic_agent import quality_check

# ============================================================
# CONFIGURATION
# ============================================================

MAX_RETRIES = 3  # Maximum number of retry attempts
RETRY_STRATEGIES = {
    "irrelevant": "Focus on finding information that directly answers: {query}",
    "too_complex": "Find simpler explanations for Grade {grade} about: {query}",
    "too_long": "Find shorter, more focused information about: {query}",
    "no_information": "Try different search terms for: {query}",
    "no_structure": "Find step-by-step instructions for: {query}"
}

# Fallback keywords (only used if LLM fails)
MATH_KEYWORDS = [
    '+', '-', '×', '÷', '*', '/', 'plus', 'minus', 'times', 
    'divided by', 'calculate', 'solve', 'equation', 'fraction',
    'decimal', 'percent', 'addition', 'subtraction', 'multiplication',
    'division', 'equals', 'sum', 'difference', 'product', 'quotient',
    'lcm', 'hcf', 'gcd', 'multiple', 'factor', 'prime', 'composite'
]

SCIENCE_KEYWORDS = [
    'photosynthesis', 'plant', 'animal', 'cell', 'organism', 'ecosystem',
    'habitat', 'food chain', 'energy', 'force', 'matter', 'chemical',
    'reaction', 'experiment', 'microorganism', 'pollution', 'climate',
    'pollen', 'flower', 'root', 'stem', 'leaf', 'seed', 'germination',
    'pollination', 'reproduction', 'biology', 'species', 'dna', 'virus'
]

COMPUTER_KEYWORDS = [
    'computer', 'software', 'hardware', 'program', 'code', 'internet',
    'browser', 'email', 'file', 'folder', 'save', 'delete', 'copy',
    'paste', 'print', 'scan', 'input', 'output', 'processor', 'memory',
    'cpu', 'ram', 'rom', 'hard drive', 'motherboard', 'operating system',
    'network', 'wifi', 'bluetooth', 'usb', 'application', 'app'
]


# ============================================================
# LLM-BASED SUBJECT DETECTION (SMARTER - CATCHES ANY QUESTION!)
# ============================================================

def _detect_subject_with_llm(query: str, current_subject: str) -> tuple:
    """
    Use LLM to detect the actual subject of the question.
    This catches ANY question, regardless of keywords!
    Returns (is_mismatch, suggested_subject, confidence, reason)
    """
    print(f"[Content Agent] Using LLM to detect subject for: {query[:50]}...")
    
    # Create a prompt for subject detection
    detect_prompt = f"""You are a subject classifier. Analyze the student's question and determine which subject it belongs to.

Student's question: "{query}"

Choose ONE subject from:
- Mathematics (math problems, numbers, calculations, algebra, geometry, fractions, equations)
- Science (biology, chemistry, physics, plants, animals, weather, space, experiments)
- Computer (technology, programming, hardware, software, internet, coding)

Also rate your confidence (0-100%).

Respond in this exact format:
SUBJECT: [Mathematics/Science/Computer]
CONFIDENCE: [0-100]
REASON: [one sentence explanation]

If the question is completely unclear or doesn't fit any subject, respond with:
SUBJECT: UNKNOWN
CONFIDENCE: 0
REASON: [explanation]"""

    try:
        # Use the existing LLM function for subject detection
        import streamlit as st
        from openai import OpenAI
        
        api_key = os.getenv("OPENAI_API_KEY") or st.secrets.get("OPENAI_API_KEY", "")
        if not api_key:
            print("[Content Agent] No API key for LLM subject detection, using keywords fallback")
            return _detect_subject_with_keywords(query, current_subject)
        
        client = OpenAI(api_key=api_key)
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": detect_prompt}],
            temperature=0.1,
            max_tokens=150
        )
        
        result = response.choices[0].message.content
        print(f"[Content Agent] LLM subject detection response: {result[:100]}...")
        
        # Parse the response
        subject_match = re.search(r'SUBJECT:\s*(\w+)', result, re.IGNORECASE)
        confidence_match = re.search(r'CONFIDENCE:\s*(\d+)', result)
        reason_match = re.search(r'REASON:\s*(.+)', result, re.IGNORECASE)
        
        detected_subject = subject_match.group(1) if subject_match else "UNKNOWN"
        confidence = int(confidence_match.group(1)) if confidence_match else 50
        reason = reason_match.group(1).strip() if reason_match else ""
        
        print(f"[Content Agent] LLM detected: {detected_subject} (confidence: {confidence}%)")
        print(f"[Content Agent] Reason: {reason}")
        
        # Map detected subject to our format
        subject_map = {
            "Mathematics": "mathematics",
            "Math": "mathematics",
            "Science": "general science",
            "Computer": "computer"
        }
        
        mapped_subject = subject_map.get(detected_subject, detected_subject.lower())
        
        # Check for mismatch
        current_lower = current_subject.lower()
        is_mismatch = False
        
        if detected_subject != "UNKNOWN" and confidence > 60:
            # Compare subjects
            if current_lower == "general science" and mapped_subject == "mathematics":
                is_mismatch = True
            elif current_lower == "general science" and mapped_subject == "computer":
                is_mismatch = True
            elif current_lower == "mathematics" and mapped_subject == "general science":
                is_mismatch = True
            elif current_lower == "mathematics" and mapped_subject == "computer":
                is_mismatch = True
            elif current_lower == "computer" and mapped_subject == "mathematics":
                is_mismatch = True
            elif current_lower == "computer" and mapped_subject == "general science":
                is_mismatch = True
        
        return (is_mismatch, mapped_subject.title(), confidence, reason)
        
    except Exception as e:
        print(f"[Content Agent] LLM subject detection error: {e}, falling back to keywords")
        return _detect_subject_with_keywords(query, current_subject)


def _detect_subject_with_keywords(query: str, current_subject: str) -> tuple:
    """Fallback keyword-based subject detection (kept for backup)"""
    print("[Content Agent] Using keyword-based subject detection (fallback)")
    query_lower = query.lower()
    
    # Count matches for each subject
    math_matches = sum(1 for k in MATH_KEYWORDS if k in query_lower)
    science_matches = sum(1 for k in SCIENCE_KEYWORDS if k in query_lower)
    computer_matches = sum(1 for k in COMPUTER_KEYWORDS if k in query_lower)
    
    # Determine suggested subject
    max_matches = max(math_matches, science_matches, computer_matches)
    
    if max_matches == 0:
        return (False, None, 0, "No clear subject detected")
    
    if max_matches == math_matches and math_matches > 0:
        suggested = "Mathematics"
    elif max_matches == science_matches and science_matches > 0:
        suggested = "Science"
    else:
        suggested = "Computer"
    
    # Check if current subject doesn't match suggested
    current_lower = current_subject.lower()
    suggested_lower = suggested.lower()
    
    is_mismatch = False
    if current_lower == "general science" and suggested_lower == "mathematics":
        is_mismatch = True
    elif current_lower == "general science" and suggested_lower == "computer":
        is_mismatch = True
    elif current_lower == "mathematics" and suggested_lower == "general science":
        is_mismatch = True
    elif current_lower == "mathematics" and suggested_lower == "computer":
        is_mismatch = True
    elif current_lower == "computer" and suggested_lower == "mathematics":
        is_mismatch = True
    elif current_lower == "computer" and suggested_lower == "general science":
        is_mismatch = True
    
    return (is_mismatch, suggested, max_matches, "Keyword detection")


def _solve_math_simple(query: str) -> str:
    """Simple math solver for basic arithmetic in mismatch cases"""
    query_clean = query.replace('?', '').replace('what is', '').replace('solve', '').strip()
    
    # Try to evaluate simple expressions
    try:
        # Replace words with operators
        expr = query_clean.replace('plus', '+').replace('minus', '-')
        expr = expr.replace('times', '*').replace('divided by', '/')
        expr = expr.replace('×', '*').replace('÷', '/')
        
        # Only evaluate if it contains numbers and operators
        if re.search(r'\d+[\+\-\*/]\d+', expr):
            # Safe evaluation (only numbers and basic operators)
            if all(c.isdigit() or c in '+-*/() ' for c in expr):
                result = eval(expr)
                if isinstance(result, float):
                    result = round(result, 6)
                return f"{expr.strip()} = {result}"
    except:
        pass
    
    return None


def _get_mismatch_response(query: str, current_subject: str, suggested_subject: str, grade: int, reason: str = "") -> str:
    """Generate a helpful response for subject mismatch"""
    
    # Format the reason nicely
    reason_text = f"\n\n*Detected because: {reason}*" if reason and reason != "Keyword detection" else ""
    
    # Try to solve if it's a math question in science
    if suggested_subject == "Mathematics":
        math_result = _solve_math_simple(query)
        if math_result:
            return f"""💡 **I notice this question is about Mathematics, but you're currently studying {current_subject}.{reason_text}**

Let me still help you solve it!

**Solution:** {math_result}

---
💡 **Tip:** For math questions, please select **Mathematics** from the subject menu next time!

Would you like me to help with any {current_subject} questions? 🤔"""
        else:
            return f"""💡 **I notice this question might be about Mathematics, but you're currently studying {current_subject}.{reason_text}**

I'll still try to help! Let me see what I can find.

---
💡 **Tip:** For best results, please select the correct subject for your question:
- 📐 Mathematics for math questions
- 🔬 Science for science questions  
- 💻 Computer for computer questions

What would you like to ask about {current_subject}? 😊"""
    
    # For other mismatches
    return f"""💡 **I notice this question seems to be about {suggested_subject}, but you're currently studying {current_subject}.{reason_text}**

I'll still try my best to help you!

---
💡 **Tip:** For the best answers, please select the correct subject:
- 📐 Mathematics for math questions
- 🔬 Science for science questions
- 💻 Computer for computer questions

Would you like to continue with {current_subject} or switch to {suggested_subject}? 🤔"""


# ============================================================
# MAIN CONTENT AGENT FUNCTION (With Critic Integration)
# ============================================================

def route_query(
    query: str, 
    subject: str, 
    grade: int, 
    intent: str = None,
    retry_count: int = 0,
    previous_feedback: str = None,
    quality_issues: list = None
) -> dict:
    """
    Main function. Called by Supervisor Agent.
    
    IMPLEMENTS:
    - Goal-Based Agent: Plans based on intent
    - ReWOO: Plans retrieval strategy before searching
    - Corrective RAG: Retries with feedback from Critic Agent
    - Reflection Pattern: Improves based on previous failures
    - LLM-based Subject Detection: Catches ANY question, no hardcoded keywords!
    
    Args:
        query: Student's question
        subject: Subject (maths, science, computer)
        grade: Grade level (4-7)
        intent: Pre-detected intent (optional)
        retry_count: Current retry attempt number
        previous_feedback: Feedback from Critic Agent on previous attempt
        quality_issues: List of quality issues from previous attempt
    
    Returns:
        dict with response_text, pipeline_used, retrieved_hits, intent, etc.
    """
    
    s = (subject or "").lower()
    
    # ============================================================
    # DEBUG: Print what's happening
    # ============================================================
    print(f"\n{'='*60}")
    print(f"[DEBUG] route_query called with:")
    print(f"[DEBUG]   query: {query[:50]}...")
    print(f"[DEBUG]   subject: {subject}")
    print(f"[DEBUG]   grade: {grade}")
    print(f"[DEBUG]   retry_count: {retry_count}")
    print(f"{'='*60}\n")
    
    # ============================================================
    # STEP 0: LLM-BASED SUBJECT MISMATCH DETECTION
    # ============================================================
    print("[DEBUG] Calling _detect_subject_with_llm...")
    is_mismatch, suggested_subject, confidence, reason = _detect_subject_with_llm(query, s)
    print(f"[DEBUG] Result: is_mismatch={is_mismatch}, suggested={suggested_subject}, confidence={confidence}, reason={reason}")
    
    if is_mismatch and confidence > 60 and retry_count == 0:
        print(f"[Content Agent] ⚠️ Subject mismatch detected! Current: {s}, Suggested: {suggested_subject.lower()}, Confidence: {confidence}%")
        print(f"[Content Agent] Reason: {reason}")
        mismatch_response = _get_mismatch_response(query, subject, suggested_subject, grade, reason)
    else:
        print("[DEBUG] No mismatch detected or retry_count > 0, setting mismatch_response = None")
        mismatch_response = None
    
    # STEP 1: PERCEPTION - Detect intent if not given
    if not intent:
        intent = _detect_intent(query, s)
    
    print(f"[Content Agent] Attempt {retry_count + 1}/{MAX_RETRIES}")
    print(f"[Content Agent] intent={intent} subject={s} grade={grade}")
    
    # STEP 2: PLANNING (ReWOO) - Plan retrieval strategy based on intent
    search_plan = _create_search_plan(query, intent, grade, retry_count, quality_issues, previous_feedback)
    print(f"[Content Agent] Search plan: {search_plan['strategy']}")
    
    # STEP 3: EXECUTION - Execute the plan using rag.py
    rag_result = _execute_search_plan(search_plan, query, grade, s)
    
    # STEP 4: BUILD INITIAL RESPONSE USING LLM (Textbook-aligned answer)
    documents = rag_result.get("documents", [])
    is_relevant = rag_result.get("is_relevant", False)
    relevance_score = rag_result.get("relevance_score", 0)
    retrieved_hits = _extract_hit_ids(documents)
    
    if documents and is_relevant:
        # Format context from retrieved textbook documents
        context = format_context_for_prompt(documents)
        
        print(f"[Content Agent] Generating LLM response from {len(documents)} documents...")
        
        # Create a temporary chat history with textbook context
        temp_history = [
            {"role": "assistant", "content": f"Here is the relevant content from your Grade {grade} {subject} textbook:\n\n{context}"}
        ]
        
        # Generate answer using LLM (WITHOUT calling RAG again)
        response_text = generate_response(
            user_message=query,
            grade=grade,
            subject=subject,
            chat_history=temp_history,
            use_rag=False
        )
        
        # Add a note that this came from textbook
        response_text = f"📚 According to your Grade {grade} {subject} textbook:\n\n{response_text}"
        
        # If there was a subject mismatch, add a helpful note
        if mismatch_response:
            # Only add the tip portion, not the whole mismatch response
            response_text = f"{response_text}\n\n---\n💡 **Note:** I noticed this question might be better suited for {suggested_subject}. For best results, please select the correct subject next time!"
        
    else:
        response_text = _get_no_results_response(query, subject, grade)
        
        # If mismatch detected, provide helpful guidance instead of generic "not found"
        if mismatch_response:
            response_text = mismatch_response
    
    # STEP 5: CRITIC EVALUATION - Check quality before returning
    critic_result = quality_check(
        answer=response_text,
        query=query,
        grade=grade,
        subject=subject,
        context="",
        retrieved_hits=retrieved_hits
    )
    
    print(f"[Content Agent] Critic score: {critic_result['score']}/100")
    print(f"[Content Agent] Critic decision: {critic_result.get('decision', 'unknown')}")
    
    # STEP 6: CORRECTIVE RAG - Retry if needed
    should_retry = critic_result.get('decision') in ['reject', 'needs_fix'] and retry_count < MAX_RETRIES - 1
    
    if should_retry:
        print(f"[Content Agent] Answer rejected. Retrying with feedback...")
        print(f"[Content Agent] Feedback: {critic_result.get('feedback', 'No feedback')}")
        
        # Get quality issues for targeted improvement
        quality_issues = critic_result.get("governance_issues", [])
        issue_types = [issue.get("type", "") for issue in quality_issues] if quality_issues else []
        
        # Recursive call with feedback
        return route_query(
            query=query,
            subject=subject,
            grade=grade,
            intent=intent,
            retry_count=retry_count + 1,
            previous_feedback=critic_result.get("feedback", ""),
            quality_issues=issue_types
        )
    
    # STEP 7: FINAL RETURN - Either approved or max retries reached
    pipeline = "RAT" if (intent == "PROBLEM" and "math" in s) else "RAG"
    
    # If max retries reached and still not approved, use improved answer from critic
    if critic_result.get('decision') not in ['approved'] and critic_result.get("improved_answer"):
        response_text = critic_result["improved_answer"]
        print(f"[Content Agent] Using Critic Agent's improved answer after {retry_count + 1} attempts")
    
    # Add retry count info to response if needed
    if retry_count > 0:
        response_text = f"(I refined this answer after {retry_count} attempt{'s' if retry_count > 1 else ''})\n\n{response_text}"
    
    return {
        "response_text": response_text,
        "pipeline_used": pipeline,
        "retrieved_hits": retrieved_hits,
        "intent": intent,
        "relevance_score": relevance_score,
        "critic_score": critic_result.get("score", 0),
        "critic_approved": critic_result.get("decision") == "approved",
        "retry_count": retry_count
    }


def _extract_helpful_tip(mismatch_response: str) -> str:
    """Extract just the helpful tip from mismatch response"""
    lines = mismatch_response.split('\n')
    tip_lines = []
    in_tip = False
    
    for line in lines:
        if '💡' in line or 'Tip:' in line:
            in_tip = True
        if in_tip:
            tip_lines.append(line)
    
    return '\n'.join(tip_lines) if tip_lines else mismatch_response[:200]


# ============================================================
# RE-WOO PLANNING (Plan upfront, then execute)
# ============================================================

def _create_search_plan(
    query: str, 
    intent: str, 
    grade: int, 
    retry_count: int,
    quality_issues: list = None,
    previous_feedback: str = None
) -> dict:
    """
    Creates a search plan based on intent and previous failures.
    Implements ReWOO (Reasoning Without Observation) paradigm.
    """
    
    # Base plan structure
    plan = {
        "strategy": "standard",
        "modified_query": query,
        "n_results": 6,
        "use_rat": False,
        "filters": {}
    }
    
    # INTENT-BASED PLANNING (Goal-Based Agent)
    if intent == "PROCEDURE":
        plan["strategy"] = "step_by_step"
        plan["n_results"] = 8
        plan["filters"] = {"block_type": ["PROCEDURE", "STEPS", "HOW_TO"]}
        
    elif intent == "DEFINITION":
        plan["strategy"] = "definition_focused"
        plan["filters"] = {"block_type": ["DEFINITION", "GLOSSARY", "TERM"]}
        
    elif intent == "COMPARE":
        plan["strategy"] = "comparison_focused"
        plan["n_results"] = 10
        plan["filters"] = {"block_type": ["COMPARISON", "DIFFERENCE", "CONTRAST"]}
        
    elif intent == "EXAMPLE":
        plan["strategy"] = "example_focused"
        plan["filters"] = {"block_type": ["EXAMPLE", "SAMPLE", "DEMONSTRATION"]}
        
    elif intent == "PROBLEM" and "math" in str(plan):
        plan["strategy"] = "math_problem"
        plan["use_rat"] = True
        
    # CORRECTIVE RAG - Adjust plan based on previous failures
    if retry_count > 0 and quality_issues:
        if "irrelevant" in quality_issues:
            plan["strategy"] = "broadened_search"
            plan["modified_query"] = _broaden_query(query)
            plan["n_results"] = 10
            
        elif "too_complex" in quality_issues:
            plan["strategy"] = "simplified_search"
            plan["modified_query"] = f"simple explanation of {query}"
            plan["filters"] = {"grade_level": ["4", "5"]}
            
        elif "no_information" in quality_issues:
            plan["strategy"] = "expanded_search"
            plan["modified_query"] = _expand_query(query)
            plan["n_results"] = 12
            
        elif "no_structure" in quality_issues:
            plan["strategy"] = "structured_search"
            plan["filters"] = {"has_steps": True}
            
        elif previous_feedback:
            plan["strategy"] = "feedback_driven"
            plan["modified_query"] = f"{query} {previous_feedback[:50]}"
    
    return plan


def _broaden_query(query: str) -> str:
    """Broaden a query for better recall"""
    broadened = re.sub(r'\b(specific|particular|exact|precise)\b', '', query, flags=re.I)
    return broadened.strip()


def _expand_query(query: str) -> str:
    """Expand query with synonyms"""
    synonyms = {
        "how": "ways method process",
        "what": "definition explanation meaning",
        "why": "reason cause purpose"
    }
    
    words = query.lower().split()
    expanded = []
    for word in words[:3]:
        if word in synonyms:
            expanded.append(synonyms[word])
    
    if expanded:
        return f"{query} {' '.join(expanded)}"
    return query


# ============================================================
# EXECUTION PHASE
# ============================================================

def _execute_search_plan(plan: dict, query: str, grade: int, subject: str) -> dict:
    """
    Execute the search plan using rag.py
    """
    
    search_query = plan.get("modified_query", query)
    use_rat = plan.get("use_rat", False)
    n_results = plan.get("n_results", 6)
    
    # Map subject name to match rag.py expectations
    subject_map = {
        "math": "Maths",
        "maths": "Maths",
        "mathematics": "Maths",
        "science": "General Science",
        "general science": "General Science",
        "gs": "General Science",
        "computer": "Computer",
        "computers": "Computer",
        "cs": "Computer"
    }
    rag_subject = subject_map.get(subject.lower(), "Maths")
    
    print(f"[Content Agent] Executing plan: {plan['strategy']}")
    print(f"[Content Agent] Search query: {search_query}")
    print(f"[Content Agent] n_results: {n_results}, use_rat: {use_rat}")
    print(f"[Content Agent] Mapped subject: {subject} -> {rag_subject}")
    
    try:
        rag_result = query_knowledge_base(
            query=search_query,
            grade=grade,
            subject=rag_subject,
            n_results=n_results,
            use_rat=use_rat
        )
        return rag_result
        
    except Exception as e:
        print(f"[Content Agent] Search execution error: {e}")
        return {
            "documents": [],
            "is_relevant": False,
            "relevance_score": 0.0,
            "query_related_to_subject": True
        }


# ============================================================
# RESPONSE BUILDING (Fallback when no documents found)
# ============================================================

def _extract_hit_ids(documents: list) -> list:
    """Extract chunk IDs from retrieved documents."""
    ids = []
    for doc in documents[:6]:
        metadata = doc.get('metadata', {})
        chunk_id = metadata.get('chunk_id', '')
        if chunk_id:
            ids.append(chunk_id)
        else:
            content = doc.get('content', '')[:50]
            if content:
                ids.append(f"chunk_{hash(content) % 10000}")
    return ids


def _get_no_results_response(query: str, subject: str, grade: int) -> str:
    """Response when no relevant documents are found."""
    subject_lower = subject.lower()
    
    if "math" in subject_lower:
        topics = "addition, subtraction, multiplication, division, fractions, shapes, or measurements"
    elif "science" in subject_lower:
        topics = "plants, animals, human body, weather, space, energy, or the environment"
    else:
        topics = "computer parts, using software, internet safety, or basic programming"
    
    return f"""I looked through your Grade {grade} {subject} textbook, but I couldn't find information about "{query[:50]}..."

📚 Topics covered in your {subject} textbook include:
• {topics}

💡 Suggestions:
1. Try rephrasing your question using simpler words
2. Ask about a topic from the list above
3. Switch to a different subject if your question is about something else

Would you like me to help you with one of the topics from your textbook instead? 🤔"""


# ============================================================
# INTENT DETECTION (Perception Component)
# ============================================================

def _detect_intent(query: str, subject: str) -> str:
    """
    Detects question type.
    This is the PERCEPTION component of the agent.
    """
    q = (query or "").lower().strip()
    q = re.sub(r'\s+', ' ', q)

    # MATH PROBLEM detection
    if "math" in subject or "maths" in subject:
        if re.search(r"\d+\s*[\+\-\×\÷\*\/]\s*\d+", q):
            return "PROBLEM"
        if re.search(r"\d", q) and any(op in q for op in ["+", "-", "×", "÷", "*", "/", "plus", "minus", "times", "divided by"]):
            return "PROBLEM"

    # COMPARISON questions
    comparison_patterns = ["difference between", "differentiate", "compare", "versus", "vs "]
    for pattern in comparison_patterns:
        if pattern in q:
            return "COMPARE"

    # DEFINITION questions
    if q.startswith(("what is", "what are", "define", "what's", "meaning of", "tell me about")):
        return "DEFINITION"

    # PROCEDURE questions
    if any(p in q for p in ["how to", "steps to", "procedure", "how do i", "how can i"]):
        return "PROCEDURE"

    # EXAMPLE questions
    if any(p in q for p in ["example", "show me", "give me an example"]):
        return "EXAMPLE"

    return "EXPLAIN"


# ============================================================
# TEST FUNCTION
# ============================================================

if __name__ == "__main__":
    print("\n" + "="*60)
    print("TESTING CONTENT AGENT (WITH CRITIC INTEGRATION)")
    print("="*60 + "\n")
    
    test_query = "What is a computer?"
    
    print(f"Test Query: {test_query}")
    print("This will test the Content Agent + Critic Agent integration")
    print("-" * 40)
    
    result = route_query(
        query=test_query,
        subject="computer",
        grade=6
    )
    
    print(f"\n{'='*40}")
    print("FINAL RESULT:")
    print(f"Intent: {result.get('intent')}")
    print(f"Pipeline: {result.get('pipeline_used')}")
    print(f"Critic Score: {result.get('critic_score', 'N/A')}/100")
    print(f"Critic Approved: {result.get('critic_approved', 'N/A')}")
    print(f"Retry Count: {result.get('retry_count', 0)}")
    print(f"\nResponse:\n{result.get('response_text', '')[:300]}...")
    print("="*60)