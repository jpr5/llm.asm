package start

import (
	"context"
	"errors"
	"fmt"
	"regexp"
	"slices"
	"strings"
)

// A release has its GPU images in a few regions of AWS. In another one a copy of such an image can stand in the user's own
// account, under the image's own name. Nothing has to be believed about it: the machine proves what it runs against
// the release's own values, as with the original. tie stop leaves it for the next start.

// copyTag marks a copy that start made. It is not Tag: what has that, tie stop deletes.
const copyTag = "tie-copy"

// newImage stands in a command for the id of the image that copy-image makes.
const newImage = "TIE-IMAGE"

var amiRE = regexp.MustCompile(`^ami-[0-9a-f]{8,17}$`)

// foreign: a release's GPU image, and a region where the release has none.
func foreign(s *Server) bool {
	return s.Kind == GPU && len(s.Regions) > 0 && !slices.Contains(s.Regions, s.Region)
}

// copied settles which image a server uses in a region without the release's: the account's copy, or with
// --copy-image the copy to make.
func (w aws) copied(ctx context.Context, r *Runner, s *Server) error {
	l, err := w.images(ctx, r, s, s.Region, "self")
	if err != nil {
		return err
	}
	if len(l) == 1 {
		switch l[0].State {
		case "pending":
			return fmt.Errorf("the copy of this image in your account in %s, %s, isn't finished yet: try again in some minutes", s.Region, l[0].ImageID)
		case "available", "":
			s.Copied = true
			return s.take(l[0])
		}
		return fmt.Errorf("the copy of this image in your account in %s didn't become usable (%s).  Delete it, then try again: %s", s.Region, l[0].State, s.uncopy(l[0].ImageID))
	}
	from := s.Regions[0]
	if l, err = w.images(ctx, r, s, from, s.Owner); err != nil {
		return err
	} else if len(l) != 1 {
		return fmt.Errorf("%s has %d images named %s, and this needs one", from, len(l), s.Image)
	}
	if err := s.take(l[0]); err != nil {
		return err
	}
	only := fmt.Sprintf("TIE has this image only in %s, not in %s", strings.Join(s.Regions, " and "), s.Region)
	there := ": --region " + from + stay(s, s.Region)
	// Whoever may copy an image may also see the snapshot behind it, and nobody else does
	if !w.readable(ctx, r, s, from, l[0].snapshot()) {
		if s.Copy {
			return errors.New(only + ", and its owner doesn't let other accounts copy it.  Nothing was created.  Start it where it is" + there)
		}
		return errors.New(only + there)
	}
	if !s.Copy {
		return errors.New(only + there + fmt.Sprintf(".  Or add --copy-image: AWS then copies it into your account in %s, up to %d GB, for %s, until you delete the copy", s.Region, s.DiskGB, s.CopyCost()))
	}
	s.CopyOf, s.ImageID, s.Copied = l[0].ImageID, newImage, true
	return nil
}

func (w aws) readable(ctx context.Context, r *Runner, s *Server, region, snapshot string) bool {
	if snapshot == "" {
		return false
	}
	var d struct{ Snapshots []struct{ SnapshotID string } }
	at := *s
	at.Region = region
	return r.JSON(ctx, &d, w.with(&at, "ec2", "describe-snapshots", "--snapshot-ids", snapshot, "--output", "json")...) == nil && len(d.Snapshots) == 1
}

// CopyCost is what the copy of a server's image costs, for people. AWS bills the data in it, which is no more than the disk.
func (s *Server) CopyCost() string {
	p := awsPrices[s.Region].snapshot
	if p == 0 {
		return "AWS's price for a snapshot in " + s.Region + ", which this program doesn't know"
	}
	return fmt.Sprintf("about $%.2f a month", p*float64(s.DiskGB))
}

// Uncopy is the command that deletes the copy; empty: there is none, as far as this program knows.
func (s *Server) Uncopy() string {
	if !s.Copied || !amiRE.MatchString(s.ImageID) {
		return ""
	}
	return s.uncopy(s.ImageID)
}

func (s *Server) uncopy(id string) string {
	return Line(aws{}.with(s, "ec2", "deregister-image", "--image-id", id, "--delete-associated-snapshots"))
}

// copyFirst are the commands that make the copy.
func (w aws) copyFirst(s *Server) [][]string {
	if s.CopyOf == "" {
		return nil
	}
	tags := "Tags=[{Key=" + copyTag + ",Value=" + s.CopyOf + "}]"
	return [][]string{
		w.with(s, "ec2", "copy-image", "--source-region", s.Regions[0], "--source-image-id", s.CopyOf, "--name", s.Image,
			"--tag-specifications", "ResourceType=image,"+tags, "ResourceType=snapshot,"+tags, "--query", "ImageId", "--output", "text"),
		w.with(s, "ec2", "wait", "image-available", "--image-ids", newImage),
	}
}
