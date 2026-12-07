import { Camera, ImageUp } from "lucide-react";
import { BackendStatus } from "@/components/backend-status";
import { PhotoPanel } from "@/components/photo-panel";
import { WebcamDetector } from "@/components/webcam-detector";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";

export default function Home() {
  return (
    <main className="mx-auto max-w-6xl px-4 py-10 sm:px-6 sm:py-14">
      <header className="mb-8 flex flex-col gap-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <p className="text-sm font-medium text-muted-foreground">Computer Vision and Image Processing · Final project</p>
          <BackendStatus />
        </div>
        <h1 className="max-w-3xl text-4xl font-semibold tracking-tight sm:text-5xl">Face Mask Detection</h1>
        <p className="max-w-2xl text-lg leading-relaxed text-muted-foreground">
          Find every face in a photo or live camera view and see whether each person is wearing a mask. A face detector locates the faces, and a
          convolutional neural network trained from scratch classifies each one.
        </p>
      </header>

      <Tabs defaultValue="photo">
        <TabsList aria-label="Input source">
          <TabsTrigger value="photo"><ImageUp className="h-4 w-4" aria-hidden /> Photo</TabsTrigger>
          <TabsTrigger value="webcam"><Camera className="h-4 w-4" aria-hidden /> Live webcam</TabsTrigger>
        </TabsList>
        <TabsContent value="photo"><PhotoPanel /></TabsContent>
        <TabsContent value="webcam"><WebcamDetector /></TabsContent>
      </Tabs>

      <footer className="mt-10 border-t pt-6 text-sm leading-relaxed text-muted-foreground">
        Results are estimates from a model trained on a public dataset and tested mainly on that dataset. They can be wrong, especially in poor light,
        with unusual masks or head coverings, or for small or partly hidden faces. Do not use them for decisions about people without human review.
      </footer>
    </main>
  );
}
