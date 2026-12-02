import React, { useEffect, useState } from 'react'
import { get, post } from './api'

const EXAMPLES = [
  'Do tree models beat neural networks on tabular data?',
  'How can I detect drift in a deployed model?',
  'Does retrieval reduce unsupported claims from language models?',
]

export default function App() {
  const [meta, setMeta] = useState(null)
  const [question, setQuestion] = useState(EXAMPLES[0])
  const [result, setResult] = useState(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  useEffect(() => { get('/meta').then(setMeta).catch((e) => setError(e.message)) }, [])

  async function ask(q = question) {
    setQuestion(q); setBusy(true); setError('')
    try { setResult(await post('/ask', { question: q })) } catch (e) { setError(e.message) } finally { setBusy(false) }
  }

  return (
    <div className="page">
      <h1>Ask the Research</h1>
      <p className="sub">Ask a question. The answer is built from paper abstracts and every claim points to its source.</p>
      {meta?.is_sample && <p className="banner">Searching {meta.papers} fictional sample abstracts. Run scripts/build_from_arxiv.py to index real arXiv papers.</p>}
      <form className="card" onSubmit={(e) => { e.preventDefault(); ask() }}>
        <div className="row">
          <input style={{ flex: 1, minWidth: 240 }} value={question} onChange={(e) => setQuestion(e.target.value)} aria-label="Question" />
          <button disabled={busy}>{busy ? 'Searching...' : 'Ask'}</button>
        </div>
        <div className="row">{EXAMPLES.map((q) => <button type="button" key={q} className="ghost" onClick={() => ask(q)}>{q}</button>)}</div>
        {error && <p className="error">{error}</p>}
      </form>
      {result && (
        <>
          <div className="card">
            <h2>Answer <span className="tag">{result.method === 'llm' ? 'written by language model' : 'quoted from sources'}</span></h2>
            <p>{result.answer}</p>
          </div>
          <div className="card">
            <h2>Sources</h2>
            <table>
              <thead><tr><th>#</th><th>Title</th><th>Category</th><th className="num">Match</th></tr></thead>
              <tbody>{result.citations.map((c) => (
                <tr key={c.id}><td>[{c.n}]</td><td>{c.title}<br /><span className="sub">{c.id}</span></td><td>{c.categories}</td><td className="num">{c.score.toFixed(2)}</td></tr>
              ))}</tbody>
            </table>
          </div>
        </>
      )}
    </div>
  )
}
