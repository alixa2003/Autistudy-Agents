"""
TEST ALL 3 AGENTS TOGETHER
Real-time testing with actual queries
Run: python test_agents.py
"""

import sys
import os
import time
import json
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


# ============================================================
# TEST CONFIGURATION
# ============================================================

TEST_QUERIES = [
    # Computer Questions
    {
        "query": "What are the steps of an algorithm?",
        "subject": "computer",
        "grade": 6,
        "expected_intent": "PROCEDURE",
        "expected_pipeline": "RAG"
    },
    {
        "query": "What is CPU?",
        "subject": "computer",
        "grade": 6,
        "expected_intent": "DEFINITION",
        "expected_pipeline": "RAG"
    },
    {
        "query": "Difference between hardware and software",
        "subject": "computer",
        "grade": 6,
        "expected_intent": "COMPARE",
        "expected_pipeline": "RAG"
    },
    
    # Maths Questions
    {
        "query": "What is addition?",
        "subject": "mathematics",
        "grade": 4,
        "expected_intent": "DEFINITION",
        "expected_pipeline": "RAG"
    },
    {
        "query": "What is 15 + 27?",
        "subject": "mathematics",
        "grade": 4,
        "expected_intent": "PROBLEM",
        "expected_pipeline": "RAT"
    },
    {
        "query": "Explain fractions",
        "subject": "mathematics",
        "grade": 5,
        "expected_intent": "EXPLAIN",
        "expected_pipeline": "RAG"
    },
    
    # Science Questions
    {
        "query": "What is photosynthesis?",
        "subject": "science",
        "grade": 4,
        "expected_intent": "DEFINITION",
        "expected_pipeline": "RAG"
    },
    {
        "query": "What are the planets in our solar system?",
        "subject": "science",
        "grade": 4,
        "expected_intent": "DEFINITION",
        "expected_pipeline": "RAG"
    }
]


# ============================================================
# TEST FUNCTIONS
# ============================================================

def print_header(title: str):
    """Print formatted header"""
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


def print_result(result: dict, query_info: dict, elapsed_time: float):
    """Print formatted test result"""
    
    critic_decision = result.get("critic_decision", "not_evaluated")
    if critic_decision == "approved":
        status_emoji = "✅"
    elif critic_decision == "needs_fix":
        status_emoji = "⚠️"
    elif critic_decision == "reject":
        status_emoji = "❌"
    else:
        status_emoji = "🔄"
    
    print(f"\n{status_emoji} QUERY: {query_info['query']}")
    print(f"   Subject: {query_info['subject']} | Grade: {query_info['grade']}")
    print(f"   Time: {elapsed_time:.2f} seconds")
    print(f"\n   📊 AGENT RESPONSES:")
    print(f"   ├─ Intent: {result.get('intent', 'N/A')} (Expected: {query_info.get('expected_intent', 'N/A')})")
    print(f"   ├─ Pipeline: {result.get('pipeline_used', 'N/A')} (Expected: {query_info.get('expected_pipeline', 'N/A')})")
    print(f"   ├─ Critic Score: {result.get('critic_score', 0)}/100")
    print(f"   ├─ Critic Decision: {critic_decision}")
    print(f"   └─ Retries: {result.get('retry_count', 0)}")
    
    # Show answer preview
    answer = result.get('answer', '')
    print(f"\n   💬 ANSWER PREVIEW:")
    preview = answer[:300] + "..." if len(answer) > 300 else answer
    print(f"   {preview}")
    
    # Check if intent matches expected
    if query_info.get('expected_intent'):
        if result.get('intent') == query_info['expected_intent']:
            print(f"\n   ✅ Intent MATCHED!")
        else:
            print(f"\n   ❌ Intent MISMATCH! Expected: {query_info['expected_intent']}")


def test_single_query(query_info: dict, verbose: bool = True):
    """Test a single query through all 3 agents"""
    
    try:
        from agents.supervisor_agent import process_query
        
        if verbose:
            print(f"\n{'─' * 60}")
            print(f"🔄 TESTING: {query_info['query']}")
            print(f"{'─' * 60}")
        
        start_time = time.time()
        
        result = process_query(
            query=query_info['query'],
            subject=query_info['subject'],
            grade=query_info['grade'],
            username="test_user"
        )
        
        elapsed_time = time.time() - start_time
        
        if verbose:
            print_result(result, query_info, elapsed_time)
        
        return {
            "success": result.get('success', False),
            "intent": result.get('intent'),
            "pipeline": result.get('pipeline_used'),
            "critic_score": result.get('critic_score', 0),
            "critic_decision": result.get('critic_decision'),
            "retry_count": result.get('retry_count', 0),
            "answer": result.get('answer', ''),
            "elapsed_time": elapsed_time,
            "expected_intent_match": result.get('intent') == query_info.get('expected_intent'),
            "expected_pipeline_match": result.get('pipeline_used') == query_info.get('expected_pipeline')
        }
        
    except ImportError as e:
        print(f"\n❌ Import Error: {e}")
        print("   Make sure supervisor_agent.py exists in agents/ folder")
        return {"success": False, "error": str(e)}
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return {"success": False, "error": str(e)}


def run_full_test_suite():
    """Run complete test suite for all 3 agents"""
    
    print_header("🤖 COMPLETE AGENT TEST SUITE")
    print("Testing Supervisor → Content → Critic flow")
    print(f"Total test queries: {len(TEST_QUERIES)}")
    
    results = []
    passed = 0
    failed = 0
    
    for i, query_info in enumerate(TEST_QUERIES, 1):
        print(f"\n{'─' * 60}")
        print(f"TEST {i}/{len(TEST_QUERIES)}")
        
        result = test_single_query(query_info, verbose=True)
        results.append(result)
        
        if result.get('success', False):
            passed += 1
        else:
            failed += 1
    
    # Summary
    print_header("📊 TEST SUMMARY")
    print(f"Total Tests: {len(TEST_QUERIES)}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    
    # Calculate average metrics
    scores = [r.get('critic_score', 0) for r in results if r.get('critic_score')]
    times = [r.get('elapsed_time', 0) for r in results if r.get('elapsed_time')]
    
    avg_score = sum(scores) / len(scores) if scores else 0
    avg_time = sum(times) / len(times) if times else 0
    
    print(f"\n📈 AVERAGE METRICS:")
    print(f"   Critic Score: {avg_score:.1f}/100")
    print(f"   Response Time: {avg_time:.2f} seconds")
    
    # Intent matching
    intent_matches = sum(1 for r in results if r.get('expected_intent_match', False))
    print(f"   Intent Match Rate: {intent_matches}/{len(TEST_QUERIES)} ({intent_matches/len(TEST_QUERIES)*100:.0f}%)")
    
    # Pipeline matching
    pipeline_matches = sum(1 for r in results if r.get('expected_pipeline_match', False))
    print(f"   Pipeline Match Rate: {pipeline_matches}/{len(TEST_QUERIES)} ({pipeline_matches/len(TEST_QUERIES)*100:.0f}%)")
    
    return results


def run_quick_test(query: str, subject: str, grade: int):
    """Run a single quick test"""
    test_single_query({
        "query": query,
        "subject": subject,
        "grade": grade
    }, verbose=True)


def run_interactive_test():
    """Interactive real-time testing"""
    
    print_header("🎮 INTERACTIVE REAL-TIME TEST")
    print("Type your questions and see all 3 agents work together!")
    print("Commands: 'quit' to exit, 'status' for system status")
    print("-" * 60)
    
    conversation_history = []
    
    while True:
        try:
            user_input = input("\n🧑 Student: ").strip()
            
            if user_input.lower() == 'quit':
                print("👋 Goodbye!")
                break
            
            if user_input.lower() == 'status':
                try:
                    from agents.supervisor_agent import get_system_status
                    status = get_system_status()
                    print(f"\n📊 System Status:")
                    print(f"   Emergency Active: {status['emergency_active']}")
                    print(f"   Current Agent: {status['current_agent']}")
                    print(f"   Last Intent: {status['last_intent']}")
                    print(f"   Retry Count: {status['retry_count']}")
                except Exception as e:
                    print(f"   Status error: {e}")
                continue
            
            # Parse input (format: "query | subject | grade")
            parts = user_input.split('|')
            if len(parts) >= 3:
                query = parts[0].strip()
                subject = parts[1].strip()
                grade = int(parts[2].strip())
            else:
                query = user_input
                subject = "computer"
                grade = 6
                print(f"   (Using default: subject=computer, grade=6)")
            
            print(f"\n🤖 Processing...")
            start_time = time.time()
            
            try:
                from agents.supervisor_agent import process_query
                
                result = process_query(
                    query=query,
                    subject=subject,
                    grade=grade,
                    username="interactive_user",
                    conversation_history=conversation_history
                )
                
                elapsed_time = time.time() - start_time
                
                print(f"\n{'─' * 50}")
                print(f"📊 AGENT CHAIN RESULTS:")
                print(f"   ⏱️ Time: {elapsed_time:.2f}s")
                print(f"   🎯 Intent: {result.get('intent', 'N/A')}")
                print(f"   🔧 Pipeline: {result.get('pipeline_used', 'N/A')}")
                print(f"   ⭐ Critic Score: {result.get('critic_score', 0)}/100")
                print(f"   📋 Critic Decision: {result.get('critic_decision', 'N/A')}")
                print(f"   🔄 Retries: {result.get('retry_count', 0)}")
                print(f"{'─' * 50}")
                
                print(f"\n🤖 AI Tutor: {result.get('answer', 'No answer generated')}")
                
                conversation_history.append({"role": "user", "content": query})
                conversation_history.append({"role": "assistant", "content": result.get('answer', '')})
                
            except ImportError as e:
                print(f"\n❌ Import Error: {e}")
                print("   Make sure supervisor_agent.py exists in agents/ folder")
                break
                
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")
            import traceback
            traceback.print_exc()


def test_chromadb():
    """Test ChromaDB connection and data"""
    print_header("🔍 CHROMADB DIAGNOSTIC")
    
    try:
        import chromadb
        from utils.rag import CHROMA_PATH, get_collection
        
        print(f"ChromaDB Path: {CHROMA_PATH}")
        print(f"Path exists: {os.path.exists(CHROMA_PATH)}")
        
        collection = get_collection()
        if collection:
            count = collection.count()
            print(f"Total vectors: {count}")
            
            if count > 0:
                # Get sample doc_ids
                sample = collection.get(limit=5, include=["metadatas"])
                if sample['metadatas']:
                    doc_ids = list(set([m.get('doc_id', 'N/A') for m in sample['metadatas']]))
                    print(f"Sample doc_ids: {doc_ids}")
                print("\n✅ ChromaDB is working and has data!")
            else:
                print("\n❌ ChromaDB has NO data! Run ingest script first.")
        else:
            print("\n❌ Could not get collection!")
            
    except Exception as e:
        print(f"\n❌ ChromaDB error: {e}")


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Test all 3 agents')
    parser.add_argument('--mode', type=str, default='full',
                        choices=['full', 'interactive', 'quick', 'chroma'],
                        help='Test mode')
    parser.add_argument('--query', type=str, help='Single query to test')
    parser.add_argument('--subject', type=str, default='computer', help='Subject for single query')
    parser.add_argument('--grade', type=int, default=6, help='Grade for single query')
    
    args = parser.parse_args()
    
    if args.mode == 'quick':
        if args.query:
            run_quick_test(args.query, args.subject, args.grade)
        else:
            run_quick_test("What is a computer?", "computer", 6)
            
    elif args.mode == 'interactive':
        run_interactive_test()
        
    elif args.mode == 'chroma':
        test_chromadb()
        
    else:  # full
        # First test ChromaDB
        test_chromadb()
        
        # Then run full test suite
        if input("\n\nRun full agent test suite? (y/n): ").lower() == 'y':
            run_full_test_suite()
            
            # Interactive mode at the end
            if input("\n\nEnter interactive test mode? (y/n): ").lower() == 'y':
                run_interactive_test()