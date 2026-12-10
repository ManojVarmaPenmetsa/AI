import unittest

from app.rag.workflow import route_question


class WorkflowRoutingTests(unittest.TestCase):
    def test_explicit_company_questions_bypass_ambiguous_model_routing(self):
        questions = (
            "What is my company name?",
            "What is the company name?",
            "Tell me about our company.",
            "What is our password reset policy?",
            "Connect to the company VPN.",
            "How do I reset my company password?",
        )

        for question in questions:
            with self.subTest(question=question):
                result = route_question({"current_query": question, "trace": []})
                self.assertEqual(result["selected_route"], "kb")
                self.assertEqual(result["source_used"], "kb")

    def test_greeting_still_uses_direct_route(self):
        result = route_question({"current_query": "Hi, how are you?", "trace": []})

        self.assertEqual(result["selected_route"], "direct")
        self.assertEqual(result["source_used"], "direct")


if __name__ == "__main__":
    unittest.main()
