package algorithm

import (
	"math"
)

func CalculateGlobalScore(m RankMetrics) float64 {
	engagement := float64(m.Likes*1 + m.Replies*27 + m.Reposts*20 + m.Quotes*30)
	gravity := 1.8
	timeFactor := math.Pow(m.HoursOld+2, gravity)
	return engagement / timeFactor
}

func CalculatePersonalizedScore(globalScore float64, hoursOld float64, isOshimen bool) float64 {
	score := globalScore

	if isOshimen {
		score *= 1.5
	}

	if hoursOld < 1.0 {
		score *= 1.2
	}

	return score
}
