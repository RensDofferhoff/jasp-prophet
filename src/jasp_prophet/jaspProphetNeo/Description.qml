import QtQuick
import JASP.Module

Description
{
	name		:	"jaspProphetNeo"
	title		:	qsTr("Prophet (NEO)")
	description	:	qsTr("This module offers a simple model for time series prediction.")
	version		:	"0.1.0"
	author		:	"JASP Team"
	maintainer	:	"JASP Team"
	website		:	"https://jasp-stats.org"
	license		:	"GPL (>= 2)"
	icon		:	"analysis-prophet.svg"
	hasWrappers	:	true
	preloadData	:	false

	Analysis
	{
		title	:	qsTr("Prophet")
		func	:	"Prophet"
		qml		:	"Prophet.qml"
	}
}
