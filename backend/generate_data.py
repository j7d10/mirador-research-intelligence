import csv, random, datetime
from pathlib import Path
random.seed(42)
brands=['Aster','Nova','Orion','Luma']
regions=['North','South','East','West']
themes=['battery','price','design','support','performance','camera','delivery']
positive=['Battery lasts all day and feels reliable.','Great value for the price, easy to recommend.','The design is clean and performance is smooth.','Support resolved my issue quickly.']
negative=['Battery drains too quickly during the day.','Price feels too high for what is offered.','Customer support was difficult to reach.','Performance slows down after a few weeks.']
rows=[]
for i in range(1,601):
    bad=i%37==0 or i%53==0
    score=random.randint(1,5)
    text=random.choice(negative if score<=2 else positive if score>=4 else positive+negative)
    if bad: text=random.choice(['Great great great great great.','Excellent excellent excellent.','Very fast response.'])
    rows.append({'respondent_id':f'R{i:04d}','age':random.randint(18,70),'region':random.choice(regions),'brand':random.choice(brands),'satisfaction':score,'completion_seconds':random.randint(80,900) if not bad else random.randint(10,45),'purchase_intent':random.choice(['Yes','No','Maybe']),'feedback':text,'survey_date':(datetime.date(2026,10,1)+datetime.timedelta(days=random.randint(0,55))).isoformat()})
path=Path(__file__).parent/'data'/'sample_survey.csv'; path.parent.mkdir(exist_ok=True)
with path.open('w',newline='',encoding='utf-8') as f: w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
print(path)
