# My checker approved 49 figures. One was wrong.

*By Shreyas Khandale, December 2026*

I built [FilingLens](https://sherurox.github.io/filinglens/), a free website about the annual reports of 300 US companies. Behind it, on my own computer, a small group of AI agents answers questions about those reports. Before an answer comes out, a checker looks at every figure. The checker isn't an AI. It is plain code that compares each figure with the reported one, and sends the draft back if they differ.

In my test of <!--n:crew_questions-->30<!--/n--> questions, the answers stated <!--n:figures_stated-->49<!--/n--> figures. All 49 passed.

While I was making a video about the project, I wanted proof that my tool was better than a chatbot. So I asked ChatGPT the same questions. I used the <!--n:chatbot_asked-->26<!--/n--> that have an answer in my data, with the scoring rule written down first.

The score was 24 of 26 for my tool and <!--n:chatbot_pass-->18<!--/n--> of 26 for ChatGPT. That looked like my proof.

## The misses told another story

Before using the score, I had the eight misses compared with the filings. Claude, the AI that helped me build the project, did the reading.

- Three were real mistakes: ChatGPT had answered for a different fiscal year.
- Four were fine: three used another accepted definition of net income, and one differed only in rounding.
- The last one was about Merck. ChatGPT said its revenue grew by 10.75% in 2019. My tool said it fell by 7.5%.

ChatGPT was right.

I opened both Merck reports and checked the numbers myself.

| Merck's sales, in millions | 2018 | 2019 |
|---|---|---|
| [Annual report for 2019](https://www.sec.gov/Archives/edgar/data/310158/000031015820000005/R2.htm) | $42,294 | $46,840 |
| [Annual report for 2021](https://www.sec.gov/Archives/edgar/data/310158/000031015822000003/R3.htm) | not shown | $39,121 |

Both figures for 2019 are correct. In June 2021, Merck [spun off a part of its business](https://www.sec.gov/Archives/edgar/data/310158/000031015822000003/R11.htm) as a new company, Organon. The newer report shows 2019 again without that part, so that its three years can be compared. That is normal reporting, and not the correction of an error.

The mistake was mine. My table kept the newest figure for every year. So it compared 2019 without that business to 2018 with it, and growth turned into a fall.

When I saw that ChatGPT was right and my site was wrong, it felt bad at first. I had worked hard on it. Later I was glad that the mistake was caught, and I got to work on it.

## Why my checker didn't see it

The answer took its figures from my table. The checker compared the answer with the same table. My test took its correct answers from that table too.

All three agreed, because they had the same source. "49 of 49" never meant that the figures were right. It meant that they matched my table.

## It wasn't only Merck

The company pages used the same table. I compared the growth and margins they showed with the first reports. In <!--n:restated_company_years-->98<!--/n--> of 2,160 company-years, at <!--n:restated_companies-->57<!--/n--> companies, at least one was off by more than one percentage point. In <!--n:restated_opposite-->20<!--/n--> cases, even the direction was wrong: growth shown as a fall, or a fall as growth.

I stopped the video and fixed the site first.

Now all figures of a year come from the first annual report that covers it. That report also shows the year before, counted in the same way.

The wrong answer is still in the [question gallery](https://sherurox.github.io/filinglens/gallery/#test-025), with a correction next to it. I could have removed it quietly, but I think the mistake is useful to others.

## So who won?

Nobody. Read closely, both had 23 of 26 right. My tool also held back two answers, and got Merck wrong. ChatGPT got the three years wrong. It was one run with 26 questions, and it wasn't a clean one: I asked them in two long chats, and ChatGPT switched to a smaller model on the way. The video doesn't claim a win.

## What I took from it

Look at the failures yourself, not only at the score. If I had stopped at 24 against 18, I would have published a victory that wasn't one, and the wrong figures might still be online.

And ask where your check gets its truth from. If it's the same place as the answer, it can only tell you that the two agree.

If you want the whole picture, [watch the video](https://sherurox.github.io/filinglens/demo/) first, and then look at the [code and documents on GitHub](https://github.com/sherurox/filinglens). If you see something to improve, or a serious mistake, please [tell me](https://github.com/sherurox/filinglens/issues).

---

*The rule, ChatGPT's answers, the reading and the list of affected companies are in the [repository](https://github.com/sherurox/filinglens/blob/main/docs/EXPERIMENTS.md#version-111-how-a-wrong-figure-was-found). Claude helped me build FilingLens and write this post. FilingLens is not investment advice.*
