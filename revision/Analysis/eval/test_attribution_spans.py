import unittest
from attribution_spans import char_to_tok, fg_tok_in, response_bounds, smiles_tok_in, smiles_spans


class TestAttributionBoundaries(unittest.TestCase):
    def test_ether(self):
        t = '<answer>prompt</answer><|think_start|>text <answer>x</answer> </think> <|think_end|><|answer_start|>C=O<|answer_end|>'
        i,j,a,b = response_bounds(t, 23)
        self.assertEqual(t[a:b], 'C=O')
        self.assertIn('<answer>', t[i:j])
        self.assertIsNone(response_bounds(t[:-5], 23))

    def test_boundary(self):
        self.assertEqual(char_to_tok([(0,0),(0,2),(2,5),(5,6)],1,3,'>CC</a'),[1,2])
        self.assertEqual(char_to_tok([(0,2),(2,3),(3,5)],1,4,'> C <'),[1])
        self.assertEqual(char_to_tok([(0,2),(2,3),(3,5)],1,4,'>   <'),[1])
        self.assertEqual(fg_tok_in([(0,6),(6,9)],' Aldehyde',0,9,['aldehyde']),{0,1})

    def test_smiles(self):
        s=' COc1cc(CO)cc(OC)c1CCCCCCCCCCCCCCO[Si](C)(C)C(C)(C)C.'
        tok,found=smiles_tok_in([(0,3),(3,len(s)-1),(len(s)-1,len(s))],s,0,len(s))
        self.assertEqual(found,[s[1:-1]])
        self.assertEqual(tok,{0,1})
        s='(CC(C)O.NCCCl). CCCCO. CC(C)C(C)C'
        self.assertEqual([f for _,_,f in smiles_spans(s,0,len(s))],['CC(C)O.NCCCl','CC(C)C(C)C'])
        self.assertFalse(list(smiles_spans('CCC.CCC',0,3)))

    def test_prompt_and_incomplete(self):
        p='<think> </think> <answer> </answer>'
        t=p+'<think>an <answer> mention</think><answer>CC</answer>'
        i,j,a,b=response_bounds(t,len(p))
        self.assertEqual([t[i:j],t[a:b]],['an <answer> mention','CC'])
        self.assertIsNone(response_bounds(t[:-3],len(p)))


if __name__ == '__main__':
    unittest.main()
