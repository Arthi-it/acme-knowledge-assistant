import json
import pickle
from rag import answer

def evaluate():
    """
    Evaluate the RAG system on hand-written Q&A pairs.
    Tracks:
    - Hit rate (does answer contain expected keywords/phrases?)
    - Citation quality (do citations contain the expected content?)
    - Retrieval count (how many docs were found?)
    """
    
    print("\n" + "=" * 70)
    print("🧪 EVALUATION STARTED")
    print("=" * 70)
    
    # Load eval set
    eval_data = json.load(open("eval/eval_set.json"))
    
    # Load metadata for citation validation
    try:
        meta = pickle.load(open("data/processed/meta.pkl", "rb"))
    except:
        print("❌ Metadata not found. Run ingest first.")
        return
    
    results = []
    hit = 0
    miss = 0
    
    for idx, test_case in enumerate(eval_data, 1):
        question = test_case["question"]
        expected = test_case["expected"]
        mode = test_case.get("mode", "qa")
        filters = test_case.get("filters", {})
        
        print(f"\n[Test {idx}/{len(eval_data)}] {question}")
        print(f"  Mode: {mode} | Expected: '{expected}'")
        if filters:
            print(f"  Filters: {filters}")
        
        # Run answer function
        response = answer(question, filters, mode)
        
        answer_text = response.get("answer", "").lower()
        citations = response.get("citations", [])
        retrieved_count = response.get("retrieved_count", 0)
        
        # Check if expected keyword is in answer
        is_hit = expected.lower() in answer_text
        
        # Try to validate citations
        citation_bodies = []
        for citation_id in citations:
            for meta_doc in meta:
                if meta_doc.get("id") == citation_id:
                    citation_bodies.append(meta_doc.get("body", "").lower())
                    break
        
        citation_contains_expected = any(
            expected.lower() in body for body in citation_bodies
        )
        
        if is_hit:
            hit += 1
            status = "✅ HIT"
        else:
            miss += 1
            status = "❌ MISS"
        
        results.append({
            "question": question,
            "expected": expected,
            "hit": is_hit,
            "retrieved": retrieved_count,
            "citations_count": len(citations),
            "citation_valid": citation_contains_expected,
            "answer_preview": answer_text[:60] + "..." if len(answer_text) > 60 else answer_text
        })
        
        print(f"  Result: {status}")
        print(f"  Retrieved: {retrieved_count} docs | Citations: {len(citations)}")
        print(f"  Citation valid: {'✅' if citation_contains_expected else '❌'}")
        print(f"  Answer: \"{results[-1]['answer_preview']}\"")
    
    # Summary
    print("\n" + "=" * 70)
    print("📊 EVALUATION SUMMARY")
    print("=" * 70)
    
    hit_rate = (hit / len(eval_data)) * 100 if eval_data else 0
    
    print(f"\n✅ Hits: {hit}/{len(eval_data)}")
    print(f"❌ Misses: {miss}/{len(eval_data)}")
    print(f"📈 Hit Rate: {hit_rate:.1f}%")
    
    # Citation quality
    valid_citations = sum(1 for r in results if r["citation_valid"])
    citation_quality = (valid_citations / len(results)) * 100 if results else 0
    
    print(f"\n📌 Citation Quality: {valid_citations}/{len(results)} ({citation_quality:.1f}%)")
    
    # Average retrieval
    avg_retrieved = sum(r["retrieved"] for r in results) / len(results) if results else 0
    print(f"📊 Avg Retrieved Docs: {avg_retrieved:.1f}")
    
    # Breakdown by mode
    modes = {}
    for r in results:
        mode = "unknown"
        for test_case in eval_data:
            if test_case["question"] == r["question"]:
                mode = test_case.get("mode", "qa")
                break
        
        if mode not in modes:
            modes[mode] = {"hit": 0, "total": 0}
        
        modes[mode]["total"] += 1
        if r["hit"]:
            modes[mode]["hit"] += 1
    
    print(f"\n🔄 Mode Breakdown:")
    for mode, stats in modes.items():
        mode_rate = (stats["hit"] / stats["total"]) * 100 if stats["total"] > 0 else 0
        print(f"  {mode}: {stats['hit']}/{stats['total']} ({mode_rate:.1f}%)")
    
    print("\n" + "=" * 70)

if __name__ == "__main__":
    evaluate()